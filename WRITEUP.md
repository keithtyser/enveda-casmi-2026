# 4th Place Solution: Gated Multi-Modal Ranking & Bidirectional Reranking

**Team** · `keithtyser`, `russcore`, `dzjiann`, `mitubant`, `ngyzly` · Jensen's mole(cule)s  
**Result** · 4th of 7,425 teams · 0.465 private MRR@25 · 0.526 public MRR@25

Thank you to Enveda and Kaggle for putting together such an interesting competition. The dataset gave us real tandem spectra of natural products. The hosts also answered a steady stream of tough questions on external data and reproducibility in public. Thank you also to `russcore`, `dzjiann`, `mitubant` and `ngyzly` for building, auditing and pushing back on each other's ideas.

This was a tough, fun competition to navigate. With 7,425 teams and a small public split, every late choice felt tense. Chasing tiny public gains tempted everyone into adding brittle rules. We spent as much effort auditing data and cutting weak ideas as we spent training models. The hardest part was deciding what to try, what to trust and what to throw away.

Our own final pick showed how noisy the public split can be. We chose a blend that led our conservative blend by 0.002 publicly (0.526 versus 0.524). On the private split, that pick finished fourth at 0.465. Meanwhile, our conservative blend reached 0.476 and Stage 1 alone scored 0.472. Below, we walk through the full system from raw spectrum to the final 25 structures. We share what worked, what backfired and where our local checks misled us.

## TLDR

Stage 1 builds a candidate list for each molecule and ranks it, and a reranker then reorders close isomers.

- **Find candidates.** We searched databases by neutral mass and used beam search to generate new structures from the fragment peaks.
- **Rank them.** Stage 1 scored the candidates with seven core model families, and a learned gate balanced database evidence against generation evidence.
- **Rerank close isomers.** Four Transformers predicted structures from peaks and peaks from structures, and their votes reordered the candidates. We then restored the original spread of log-probabilities, so the gate kept its meaning.
- **Return 25 distinct structures.** We removed stereochemistry before canonicalizing tautomers, then kept the first SMILES for each scoring key.
- **Check the whole pipeline.** We gave three classes equal weight across 4,499 development molecules and replayed Stage 1 lists for 635 molecules.

We selected the blend that scored **0.526** on the public leaderboard, and it finished fourth at **0.465** on the private leaderboard. Privately, Stage 1 alone scored 0.472 and our more conservative blend scored **0.476**.

## 1. Local CV and validation

The metric scores the rank of the first correct structure. If that structure appears at rank `r` in the top 25, the molecule earns `1/r`. A missing answer or an empty list earns zero, and mean reciprocal rank at 25 (MRR@25) includes those zeros.

We can therefore lose points in two ways: search can miss the correct structure, or the ranker can put it too low. Local validation had to expose both failures, so every molecule stayed in every average.

### Why local validation was hard to trust

Standard fold splitting misses a deeper trap in this competition. Many strong pretrained mass-spec backbones learn from published open libraries that overlap with natural-product evaluation sets. Those evaluation molecules are also already public. Because of that overlap, retrieval metrics against PubChem or COCONUT can look much stronger locally than on unseen compounds.

We could not erase upstream overlap inside every released pretrained backbone we used. Instead, we trained our own scoring families and adapters strictly inside fold splits, and we excluded 755 holdout keys from adapter training. Even then, we used local CV to compare models rather than predict the leaderboard.

### Balance the classes before comparing models

Our shared cross-validation (CV) protocol grouped 498,699 training spectra by their 256,710 structures, so every scan of a structure stayed in the same fold. We fitted the stacking and calibration models on out-of-fold predictions. Each prediction therefore came from a model that had never trained on that structure.

The development molecules were far from balanced. Class 2 made up 84.4% of our 4,499 development molecules, so a simple average would mostly measure that one class. We did not know the private class mix, so we gave each class one third of the score. We fixed those weights before we selected any model with them.

| Development panel | Molecules | Weight in balanced CV | What the search could use |
|---|---:|---:|---|
| Class 1 · Enveda timsTOF | 29 | 1/6 | Reference spectra from a different library |
| Class 1 · GNPS | 374 | 1/6 | Reference spectra from a different library |
| Class 2 · In database | 3,795 | 1/3 | A database structure, without its reference spectra |
| Class 3 · Novel | 301 | 1/3 | Neither a database match nor reference spectra for that structure |

We weighted the four panel means as the table shows. The evaluator assigned Class 2 when the answer key matched a PubChem structure within 2 ppm or a COCONUT structure. The remaining queries without reference spectra formed Class 3.

Three rules kept the answers away from the models. A coordinator held the answer key and ran the evaluator, so the modeling data contained no answers. We never used labels to insert a missing answer into a list. The shared catalog contained every development answer, so we also excluded catalog membership from the features.

Repeated tuning can still overfit these panels, so we used balanced CV to compare models and not to forecast the leaderboard.

### Choose checkpoints on difficult candidates

The reranker consists of four Transformers, and each one carries five small sets of trained weights called adapters (Section 4). Its only job is to separate structures that share a formula, so we selected its checkpoints on that job.

**Holdout exclusion.** We excluded holdout structures from adapter training by both raw and canonical keys. The roster had 733 entries, and alternate keys brought the exclusion count to 755 for the adapter trained only on measured spectra. Its training pools had zero matches across five folds. All 20 adapter records also showed zero holdout keys among the candidates used for checkpoint selection.

**Ranking test.** We chose checkpoints on a separate panel of 176 Class 3 molecules. Each list already contained the answer, so this test isolated ranking skill from search. We added similar structures with the same formula, aiming for 48 candidates per list. The lists ranged from 3 to 64, because we kept longer lists and some formulas ran out of distinct isomers.

**Selection score.** We wanted checkpoints that could handle sparse scans and unfamiliar instruments, so we ranked them by a weighted average of three MRR@25 scores.

| Scoring direction | Input scans | Weight |
|---|---|---:|
| Peaks to structure (P2S) | Original scans | 35% |
| Peaks to structure (P2S) | QTOF label and up to the 24 strongest peaks per scan | 35% |
| Structure to peaks (S2P) | Original scans | 30% |

### Replay the lists that Stage 1 actually produced

The checkpoint panel always contains the answer, but real candidate lists do not. We therefore tested the reranker on lists that Stage 1 had actually produced, misses included.

We saved the Stage 1 candidates, sources and probabilities for three disjoint groups of 152, 301 and 182 molecules. Before reranking, we checked that replay reproduced the original predictions byte for byte. GPU workers then scored candidates without labels, and a separate CPU evaluator read the answers. It counted all 635 molecules, including misses and unchanged lists.

A fixed four-Transformer blend raised local MRR@25 from **0.867369 to 0.885616**. Scores improved for 53 molecules, worsened for 27 and stayed unchanged for 555. Both larger groups improved, but MRR@25 fell from 0.945998 to 0.907145 for the 152 natural products.

Replay had three limits. Only 23 of the 635 molecules belonged to Class 3, so it told us little about novel structures. One group got worse, so the gain depended on which molecules we tested. The replay blend also used full candidate lists, while the final solution capped each source separately and changed the Transformer weights.

![Class 2 supplied 84.4% of the 4,499 molecules but one third of the CV score. The fixed replay blend improved two groups and hurt the natural products.](figures/fig1_validation_architecture.png)

## 2. Build the candidate list

A ranker can promote only a structure that is on the list. We therefore searched by two routes and merged the results into one list per molecule.

We first grouped the scans of each query molecule. Both routes can return the same structure, so we recorded every source for each candidate.

**Database search.** A known molecule should sit in a structure database at the right mass. We converted each precursor `m/z` to a neutral mass using the ion charge, adduct and molecule count. For `[M+H]+`, for example, we subtracted 1.007276 Da. We searched PubChem by mass and included natural products from LOTUS and COCONUT. We also included open biological structures from LIPID MAPS LMSD, ChEBI, PubChemLite and NPAtlas.

We also compared each query with reference spectra from MSnLib, MassBank, GNPS, MoNA and the competition training library. Some queries matched a training-library spectrum almost exactly. We required a cosine similarity of at least 0.95 and a lead of at least 0.03 over the next candidate. We trusted such a match more than any model score. We call these queries **protected**, and no later step could change their original ranking.

**De novo generation.** A novel molecule appears in no database, so a model must write its structure. Transformers read the peaks and wrote candidate structures as SMILES strings. Our wide beam search kept up to 128 partial sequences at each decoding step. For unprotected queries, two more decoders each used a beam width of 64.

We discarded extra proposals that duplicated a structure on the original list, then added up to eight new structures per query. To pick them, we combined decoder ranks, fingerprint matches and agreement with spectra predicted by FIORA-v2.

**Data provenance.** Every external database and checkpoint passed a strict provenance audit. We excluded NIST20/23, METLIN, commercial AnalytiCon/MEGx subsets, copyleft AGPL libraries (BMDMS-NP) and historical CASMI test benchmarks.

![Database search and de novo generation feed a shared list. Stage 1 scores it, four Transformers update the active candidates, and the final check keeps 25 distinct keys.](figures/fig2_end_to_end_system.png)

## 3. Stage 1 combines the evidence

Candidates on one list often share a formula and a mass. Mass cannot rank them, so Stage 1 asks which structure best explains the measured peaks. It answers in three steps.

1. **Seven core model families** each score one kind of evidence, and five checkpoints per family give 35 scoring models.
2. **The first ranker** combines those scores with other signals, for 106 features per candidate.
3. **Three gated rankers** then balance database candidates against generated ones.

### Seven core model families

Each family measures a different kind of agreement between a candidate and the spectrum. Additional fingerprint models helped retrieve and score candidates.

| Family | What it measures |
|---|---|
| FormulaCF | How well the precursor and fragments support the element counts in a formula |
| MIST | How closely the candidate's molecular fingerprint matches the fingerprint predicted from annotated peaks |
| FRNet | Which peaks a candidate can explain by breaking one or two bonds |
| Fragment cross-encoder | How measured peaks match specific fragments that the candidate could produce |
| High-resolution spectrum predictor | How closely predicted peak intensities agree with the measured spectrum |
| GINE spectrum predictor | How well a graph network predicts the spectrum from the atoms and bonds |
| SpecGPT | How likely the observed peak sequence is given the structure |

### The first ranker

No single family is right for every molecule, so a ranker learned how to weigh them. Its 106 features included the model scores, reference similarities and biological priors. The ranker itself is an ensemble of 36 LightGBM, 12 XGBoost and 4 ListNet weight vectors. For selected features, we constrained the score to move in only one direction as the feature increased.

### Three gated rankers

The last step ranks two kinds of candidate together: database structures and structures that only a generator proposed. The risk is dilution: probabilities on one list sum to one, so every speculative structure takes probability from the other candidates. A few extra proposals can therefore weaken a strong database match.

To prevent this, each of three rankers has two outputs, or **heads**, and a **gate**.

- The **database head** scores the original list and gives zero probability to the extra proposals.
- The **generation head** scores the expanded list, so a candidate from the original list can receive probability from both heads.
- The **gate** sets how much weight each head receives, and each ranker learned its gate from the original list. We added 0.85 to the database log-odds, then converted them to a probability `g`.

For candidate `c`, the two heads contribute probabilities `p_D` and `p_G`.

$$s(c) = g\,p_D(c) + (1-g)\,p_G(c)$$

An extra proposal earns only the generation term, so a high `g` keeps it from taking much from a strong database match.

Separate LightGBM models supplied the head scores, and we averaged the three rankers' scores with weights 0.50, 0.35 and 0.15. Stage 1 alone scored **0.512 public and 0.472 private**.

The reranker in Sections 4 and 5 updates both heads inside each ranker and reuses every gate unchanged.

## 4. Score isomers in both directions

Stage 1 often has to choose between isomers, which share a formula and differ only in how the atoms connect. We trained four Transformers on that contrast and asked each one the same question from two sides.

We rescored only part of each list, and protected queries stayed untouched. For every other query, we merged duplicate scoring keys and preferred the database entry when both routes supplied the same key. We then selected up to 128 database candidates and 128 non-database candidates by Stage 1 score. Neither group could use the other's spare slots. We call these shortlisted candidates **active**.

### What the Transformers learned

Each base Transformer already linked peaks and structures in both directions. We froze it and trained low-rank adapters (LoRA) in five folds. Each adapter is a small set of weights that learned to distinguish isomers. Training ran in up to three rounds.

1. **Mixed round.** Measured spectra cover a limited set of structures, so we added synthetic spectra. Our five-fold FIORA-v2 simulator produced six spectra for each of 250,000 structures, or 1.5 million spectra. It simulated `[M+H]+` and `[M-H]-` at 10, 20 and 40 eV. Three adapters trained on equal numbers of measured and synthetic examples.
2. **Isomer round.** The same three adapters learned to rank 16 same-formula candidates using measured spectra. The fourth adapter skipped the mixed round and used only measured spectra.
3. **Final round.** All four adapters trained again on larger isomer lists and harder inputs. Two started from a 50/50 average of their mixed-round and isomer-round weights, and the other two started from their isomer-round weights.

| Transformer | Start of the final round | LoRA rank | Replay weight | Selected weight |
|---|---|---:|---:|---:|
| Natural products | 50/50 average of mixed and isomer rounds | 128 | 0.25 | 0.32 |
| Long scans, mixed training | Isomer round after the mixed round | 128 | 0.25 | 0.29 |
| Long scans, measured only | Isomer round on measured spectra only | 64 | 0.23 | 0.25 |
| Multi-scan, 316M parameters | 50/50 average of mixed and isomer rounds | 128 | 0.27 | 0.14 |

The replay weights belong to the fixed blend in Section 1, and the selected weights went into the final solution.

The final round used only measured spectra and paired each answer with 23 same-formula alternatives, chosen as close matches by Morgan fingerprint similarity. The loss rewarded the correct ranking in both directions. It added a penalty when the answer led the strongest wrong candidate by less than 1.5 score units. We weighted the KL divergence from the starting model by 0.15 to limit changes in token predictions for correct examples.

We also made the inputs harder, so that the adapters could handle sparse scans and unfamiliar instruments. For each scan, we drew a random instrument label with 50% probability. Independently, with 50% probability, we kept only the strongest peaks, drawing the limit from 10 to 55. We also varied collision energy by up to 4 eV and peak intensities by up to 15%.

On the 176-molecule panel, 19 of 20 adapters improved on their starting checkpoint, and we kept the starting checkpoint for the remaining adapter. The gains were small, at most 0.006 in the selection score. We padded the rank-64 factors with zeros for export and stored all 20 adapters as INT8. After reconstruction, every factor had a cosine similarity above 0.99995 to its original weights.

### How we combined the scores at inference

We averaged the five adapter weight updates in FP32 before applying them to each base model, which left four Transformers to run. Each summed the log-probabilities of the target tokens in two directions.

- **Peaks to structure (P2S).** How well do the peaks predict the candidate's formula and SMILES? We averaged scores from the original instrument label and a second pass with the QTOF label.
- **Structure to peaks (S2P).** Given the structure and scan conditions, how likely are the measured peaks?

The two directions test one match from opposite sides: a good candidate should follow from the peaks and should also explain them.

A molecule can have several scans, and the multi-scan model read up to three of them together for P2S. For S2P, it scored each scan separately, reused the structure prefix across scans and averaged the results. The other models scored up to four scans separately.

For those models, when a candidate had scores for only some scans, we filled each gap with that scan's median across database candidates. If the list lacked database candidates, we used all candidates as the reference.

A model should not earn credit for favoring its own proposal. When only one Transformer family had generated a non-database candidate, we masked that family's scores for it.

Finally, we put the scores on one scale. We standardized each direction separately across candidates for that query and clipped the z-scores to ±3.5. We gave P2S and S2P equal weight, then applied the selected Transformer weights. We renormalized over available scores and standardized the blend again.

## 5. Rerank without changing the gate

The blend gives each active candidate one z-score, and the obvious update adds that z-score to the candidate's log-probability. That update has a side effect.

Adding votes usually pulls a head's log-probabilities further apart, so the top candidate takes a larger share of its head. The gate passes that larger share into the mixed score. A database candidate can then pass a generated one although the gate did not change. When Stage 1 and the reranker agree, the sum can also concentrate too much probability on one structure.

**Variance-preserving reranking** keeps the reordering and removes the sharpening. It lets the reranker change the order, then restores the original spread of log-probabilities. The reranker decides who leads inside a head, and Stage 1 still decides how confident that head is.

### The update

We updated each head of each ranker separately. The database head updated only active database candidates, while the generation head could update any active candidate. In both cases, we skipped probabilities at or below `1e-12`.

1. **Scale the signal.** We standardized the blend against active database candidates for the database head and all active candidates for the generation head. We clipped each result `z` to ±3.5.
2. **Add the reranker.** Let `x = log p` be the logits of the entries we update. We used `w = 1.20` for the database head and `w = 2.00` for the generation head. The clipped standard deviation ties the size of the vote to the head's own spread.

   $$u = x + w\,\mathrm{clip}(\mathrm{sd}(x),1,4)\,z$$

3. **Restore the spread.** We centered the new logits and restored the original mean and standard deviation. We used the actual standard deviations here, even when they fell outside the range 1 to 4.

   $$v = \mathrm{mean}(x) + \big(u-\mathrm{mean}(u)\big)\frac{\mathrm{sd}(x)}{\mathrm{sd}(u)}$$

4. **Restore the total.** We applied softmax to `v` and multiplied by the original probability sum of the updated entries. All other entries kept their probabilities, and we mixed the heads again with the same gates and ranker weights.

We skipped rescaling when either standard deviation was at most `1e-8`, and a single eligible entry kept its original probability.

### Why the mixed ranking can change

Consider one ranker with a database gate of 0.60. The database head gives A and B probabilities of 0.60 and 0.40, and the generation head gives C all its probability. After mixing, A scores 0.360, B scores 0.240 and C leads with 0.400.

Suppose the reranker prefers B and gives A and B z-scores of −1 and +1.

- **Add the reranker.** The standard deviation (SD) of the database logits rises from 0.203 to 0.997. B now holds 88% of the database head, and its mixed score of 0.528 beats C.
- **Restore the spread.** The SD returns to 0.203, and B's mixed score falls to 0.360. B still beats A within the database head, but **C leads again after mixing**.

The reranker did its job, because it moved B ahead of A. It did not overrule the gate in the contest between B and C. The figure shows these three states before the rank 1 check in Section 6.

![Worked example with three invented candidates. Rescaling keeps B ahead of A within the database head but moves C ahead of B after mixing.](figures/fig3_bidirectional_variance_graft.png)

## 6. Keep 25 distinct answers

The reranked scores are not yet the final list. Three more steps check rank 1, favor natural products below it and remove duplicate answers.

**Check rank 1.** Rank 1 carries the most credit, and a wrong leader costs at least half the molecule's score. The boldest leader is a structure that our databases do not contain. Its lead depends on the gate, and the gate is only an estimate, so we asked for a margin of safety.

When a non-database candidate led, we doubled the database odds in every gate and mixed the heads again. If a database candidate led under the doubled odds, we promoted it to rank 1. The former leader moved to rank 2, and the other candidates kept their order. Otherwise, the order stayed as it was.

In the example above, suppose only the generator found C. Doubling the odds raises `g` from 0.60 to 0.75, so B now scores 0.450 against C's 0.250. The check promotes B, and C takes rank 2, where it can still earn half credit.

Here the check returns the lead to B. The two steps still do different work: rescaling keeps each head's confidence, and the check adds a safety margin for rank 1 only.

**Favor natural products below rank 1.** With rank 1 fixed, we standardized the Ertl natural-product scores for ranks 2 through 25 and clipped them to ±4. We added 0.10 times that value to each log-score to favor structures that resemble natural products.

**Remove duplicate keys.** The metric compares scoring keys, and different SMILES can share one key, so a second SMILES with the same key wastes a slot. We built each key in the same order as the metric. We used RDKit 2026.03.3 to remove stereochemistry first, canonicalize tautomers and take the first 14 characters of the InChIKey. We capped both tautomer enumeration and transformations at 1,000.

The order matters, because keeping stereochemistry during enumeration can change which forms RDKit considers. A correct structure can then receive a different key and score zero. In a 300,000-structure sample, changing the order changed 0.52% of natural-product and metabolite keys and 0.03% of PubChem keys.

We kept the first SMILES for each distinct key and filled gaps from earlier lists. A qualifying match from the external spectral libraries could then take rank 2.

**Verify every list.** We checked each changed list for 25 valid, distinct keys and verified that protected lists stayed byte-identical. If reranking failed for a molecule, we kept its Stage 1 predictions.

## 7. What changed on the leaderboard

We can compare nine complete configurations on both leaderboards. Our selected solution led them on the public leaderboard, and the conservative blend led them on the private leaderboard. Several settings changed together, so the score differences describe complete configurations. In the table, a shift of 3 subtracts 3 from the database log-odds when enough Transformers favor a non-database candidate.

| Configuration | Public MRR@25 | Private MRR@25 | Main settings |
|---|---:|---:|---|
| Conservative blend | 0.524 | **0.476** | Five Transformers, MIST and IsoCross with rescaling |
| Stage 1 alone | 0.512 | 0.472 | No bidirectional reranking |
| Five Transformers without rescaling | 0.517 | 0.470 | MIST and IsoCross, original instrument label only for P2S |
| **Selected four Transformers** | **0.526** | **0.465** | Equal direction weights, rescaling, unchanged gates |
| Adaptive weight and shift 3 | 0.523 | 0.464 | Stronger database update when Stage 1 lacked confidence |
| 50% reciprocal rank fusion | 0.513 | 0.464 | Half rank scores, half continuous scores |
| Local regioisomers | 0.505 | 0.454 | Added candidates by moving substituents around rings |
| Shift 12 | 0.443 | 0.400 | Three votes required, 75% reciprocal rank fusion |
| Shift 30 | 0.439 | 0.397 | Three votes required, 75% reciprocal rank fusion |

![Public and private MRR@25 for nine configurations. Relative to Stage 1, the selected blend gained 0.014 publicly and lost 0.007 privately.](figures/fig4_ablations_and_lessons.png)

### Why we chose four Transformers

We had to choose before we saw the private scores, and two signals favored the four-Transformer blend. The four Transformers had improved overall MRR@25 in replay, and our final blend led the conservative blend by 0.002 publicly.

The private leaderboard reversed that order. The conservative blend beat Stage 1 by 0.004 and our selection by 0.011, while our selection finished 0.007 below Stage 1. A public lead of 0.002 was too small to separate two blends.

The conservative blend differed in several ways. It assigned 65% to five Transformers, 20% to MIST and 15% to IsoCross when all three supplied scores. IsoCross is a model that compares the candidates on a list with one another. The blend's update weights were smaller, at 0.15 for the database head and 1.20 for the generation head. The two blends also loaded different model packages. With several differences at once, we cannot say which one caused the private gap.

The two five-Transformer configurations differed by 0.007 publicly and 0.006 privately. The stronger one restored the spread, added the QTOF pass for P2S and reduced the generation weight from 1.80 to 1.20. We cannot attribute the gain to rescaling alone.

### What the weaker configurations taught us

**Rank fusion.** Reciprocal rank fusion replaces score gaps with rank differences, so it treats a narrow lead and a wide lead alike. The 50% blend also changed the checkpoints and gave P2S 60% of the direction weight. It scored 0.464 privately, just 0.001 below our selection.

**Local regioisomers.** We tested up to 32 nearby alternatives per query, which can rescue a missing structure or push a correct candidate lower. The configuration scored 0.454 privately, 0.018 below Stage 1, and the aggregate scores cannot tell us how often either happened.

### Why simulated novelty misled us

Replay held only 23 Class 3 molecules, so we also simulated novelty across the replay set. We kept only queries where a generator had proposed the correct structure, which left 610 of 635 replay molecules. For those queries, we removed any database credit for that structure and renormalized the database probabilities.

This setup created two traps. Keeping only 610 generation hits inflated absolute scores, while removing database credit hid the cost of displacing a correct database match. Dropping 25 shared misses alone cannot reverse two blends, because it scales both means equally. The reversal came from rewarding bold shifts toward generation without measuring the damage to database queries.

We used this test to judge a gate shift, which moved the gate toward generation when enough Transformers favored a non-database candidate. Shift 3 required all four votes, while shifts 12 and 30 required three and also changed the reranking weights.

![The simulation kept only queries with a correct generated candidate. A gate shift can promote an existing hit but cannot add a missing answer.](figures/fig5_simulated_novelty_trap.png)

Simulated novelty ranked the configurations in the wrong order. Our local estimates put shift 30 ahead of the 50% rank blend, about 0.670 versus 0.127 MRR@25. The private leaderboard reversed that order, with 0.397 versus 0.464, and shift 12 scored 0.400 privately.

The mechanism cuts both ways: a stronger generation score can move a correct proposal up the list. When only the database found the answer, the same change can move it down. We do not know the private class mix or how often the generator found the answer. Next time, we would judge a gate change on the full replay and report how often each source found the answer.

## Code and data

Our code and adapters use the MIT license, and third-party code and databases retain their original licenses.

- **Repository:** [GitHub reproduction repo](https://github.com/keithtyser/enveda-casmi-2026) (training code, inference overlay, configurations, and `REPRODUCIBILITY.md`).
- **Notebooks:** [Selected 4th-place inference notebook (0.465 private)](https://www.kaggle.com/code/keithtyser/casmi26-v22-0-m6-p2-t4x2) and [conservative-blend inference notebook (0.476 private)](https://www.kaggle.com/code/keithtyser/casmi26-v21-1-clean-varpres-t4x2).
- **Reranker model weights:** [Quantized bidirectional Transformer adapters and serving overlay](https://www.kaggle.com/models/keithtyser/casmi26-v18-assets-v1).
- **Stage 1 datasets and base weights:**
  - [Seven-family scoring weights and reference spectra](https://www.kaggle.com/datasets/russcore/casmi-clean-d9-7of11-assets-v1) and [Stage 1 scoring code](https://www.kaggle.com/datasets/russcore/casmi-clean-d9-7of11-code-v7).
  - [PubChem neutral-mass metadata](https://www.kaggle.com/datasets/russcore/casmi-clean-pubchem-meta-v1) and [LOTUS and COCONUT natural-product bank](https://www.kaggle.com/datasets/russcore/casmi-npdb-bank-20261203).
  - [Gated ranker weights and decoder assets](https://www.kaggle.com/datasets/russcore/casmi-clean-v11e2-fixed-v1), [Stage 1 base Transformer weights](https://www.kaggle.com/datasets/russcore/casmi-clean-v11-assets-v1), and [fusion code](https://www.kaggle.com/datasets/russcore/casmi-fusion-d9s3-v4).
  - [Multi-scan 316M base Transformer weights](https://www.kaggle.com/datasets/russcore/casmi-r316-weights) and [long-scan base Transformer weights and tokenizer](https://www.kaggle.com/datasets/russcore/casmi-token-submission-s12-pm9).
  - [Official RDKit 2026.03.3 wheel](https://www.kaggle.com/datasets/metric/rdkit-2026-3-3-wheel).

Happy to answer any questions in the comments.
