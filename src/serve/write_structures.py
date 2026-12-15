#!/usr/bin/env python3
"""Write structures from spectra with the token model fitted on spectrum-first rows (format 3, alone or as a stream of a
shared model), and rank what it wrote.

Per molecule: a beam search from each of its first `--acquisitions` spectra (casmi.spectrum_likelihood.write_beam), the
written texts turned into structures (SMILES rows: parsed; tree rows: compiled, and checked against the writer's own
text), their union ranked by the summed log P(structure | spectrum) over all the molecule's spectra (`ranked`), and for a shared
model also by that plus the summed log P(spectrum | structure), each standardised within the molecule (`ranked_both`).
No label is read.
Output JSON: per molecule the ranked canonical SMILES with scores, and counts (texts written, valid molecules among them,
texts that are exactly the canonical text of their molecule).
With `--heads K` (rows that start with the formula, S219): the formula is not left to the beam. Every plausible formula
within `--ppm` of the measured mass is enumerated (casmi.formula_enumeration: arithmetic, no table), the model scores
each as the head of the row, and the beam writes structures under each of the K best; a text is kept only when its
structure has the formula of its head. `--also-free` adds the plain beam's structures to the same ranking.
With `--joint N` (a checkpoint fitted on joint rows, S230) there is one beam per molecule, from a prefix that holds its
first N acquisitions together (casmi.joint_rows); the ranking still scores every acquisition on its own. The prefix
leaves --joint-room tokens (160) for the structure, so it holds the acquisitions the fitted rows hold; a molecule whose
beam then runs into the end of the context is written again from the prefix with the old room (257, fewer acquisitions).
With `--mass-ppm P` (the mass gate) a structure whose mass is further than P ppm from every measured neutral mass goes
behind those that fit; none is dropped.
With `--joint all` (long10's all-spectra rows, S283) the prefix holds up to nine acquisitions in --joint-order, FULL
(48 peaks each, the checkpoint's context) or with `--joint-compact` COMPACT (an even peak cap so the row fits 654
tokens), exactly as the fitted views are built (joint_rows.join_all); ranking unchanged.
With `--offsets` (a checkpoint fitted on offset rows, S231) each prefix carries the precursor-minus-peak offset after
every peak (casmi.offset_rows); a prefix that would not fit keeps its ordinary form.
  python tools/write_structures.py --checkpoint <latest.pt> --queries <queries.parquet> --vocabulary <vocabulary.json> --out written.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from casmi import joint_rows, offset_rows, sketch_rows
from casmi import spectrum_likelihood as sl
from casmi import formula_budget
from casmi.spectrum_queries import load_queries
from casmi.production_merge import anchor_scores, exported_scores, exported_mass_fits, dedup_own, add_extra_keys, score_partitioned
from casmi.union_rank import fusion_weight


PROTON = 1.007276466                                             # as tools/build_structure_rows.py states a structure-only row's precursor
FUSE_WEIGHT = 1.                                                # of the spectrum-given-structure direction under --fuse fixed (set from a panel that is not c3a)


def fixed_score(total, structure_tokens, forward, peak_tokens, weight):
    """The two ranking directions on scales that do not depend on what else is in the list: the mean log-probability
    per scored token of the structure given the spectra, plus `weight` times that of the spectra given the structure.
    Arrays over the candidates of one molecule; a candidate with nothing scored in a direction gets 0 there."""
    return total / np.maximum(structure_tokens, 1) + weight * forward / np.maximum(peak_tokens, 1)


def scored_everywhere(told, seen=None):
    """Candidates scored under every acquisition: as many structure rows (`told`) and spectrum rows (`seen`) as the most
    any candidate of the molecule got. A row that could not be built (too long for the context) leaves a sum of
    log-probabilities short, and a short sum would beat every full one (an empty one is 0, the best possible)."""
    ok = told == (told.max() if len(told) else 0)
    return ok & (seen == (seen.max() if len(seen) else 0)) if seen is not None else ok


def structure_order(total, told):
    """The structure-direction order: candidates scored under every acquisition by their summed log-probability, the
    rest behind them."""
    return np.argsort(-np.where(scored_everywhere(told), total, -np.inf), kind='stable')


def structure_sums(texts, spectra, make, score, own=None):
    """(summed structure log-probability, structure rows, scored structure tokens) per candidate, and the rows scored.
    texts: [(smiles, text)]; make(smiles, text, spectrum) -> (tokens, start) or None (the row cannot be built);
    score(rows) -> one log-probability a row."""
    rows, owner = [], []
    length = np.zeros(len(texts), int)                       # scored tokens of the structure (the same under every acquisition)
    for k, (smiles, text) in enumerate(texts):
        for s in spectra:
            made = make(smiles, text, s)
            if made is not None:
                rows.append(made); owner.append(k); length[k] = len(made[0]) - made[1]
    total, told = np.zeros(len(texts)), np.zeros(len(texts), int)
    if rows:
        np.add.at(total, np.asarray(owner), score(rows) if own is None else score_partitioned(rows, owner, own, score))
        np.add.at(told, np.asarray(owner), 1)
    return total, told, length, len(rows)


def z_fused(total, forward, whole, weight=1.):
    """--fuse z: z(total) + weight * z(forward), each z over the structures every spectrum scored (`whole`); the rest -inf."""
    z = lambda v: (v - v[whole].mean()) / (v[whole].std() or 1.)
    return np.where(whole, z(total) + weight * z(forward), -np.inf)


def joint_count(text):
    """--joint: a number of acquisitions, or 'all' (all-spectra rows, S283: up to joint_rows.ALL_ACQUISITIONS)."""
    return 'all' if text == 'all' else int(text)


def all_prefix(prefixes, context, compact=False, peaks=48, compact_context=joint_rows.COMPACT_CONTEXT):
    """--joint all: one prefix over a molecule's acquisitions in the order offered, [(tokens, start)] each, built by the
    function long10's all-spectra views are built by (joint_rows.join_all, room for the longest structure), so it is the
    fitted row's prefix token for token. (tokens, start, acquisitions used, peaks kept per block)."""
    return joint_rows.join_all(prefixes, compact=compact, most=peaks, context=context, compact_context=compact_context)


def joint_prefix(prefixes, peaks, context, room=joint_rows.READ_ROOM):
    """--joint N (S230): one prefix over a molecule's acquisitions in the order offered, [(tokens, start)] each, leaving
    `room` tokens for the structure (joint_rows.READ_ROOM, 160: every acquisition a fitted joint row of 48-peak blocks
    holds). (tokens, start, acquisitions used, fallback): fallback is the prefix the readers built before Nov 17 2026
    (room joint_rows.OLD_READ_ROOM, every structure the beam can write fits) when it holds fewer acquisitions, else None."""
    joined, start, used = joint_rows.join(prefixes, most=peaks, context=context, room=room)
    fallback = None
    if room < joint_rows.OLD_READ_ROOM:
        old, _, held = joint_rows.join(prefixes, most=peaks, context=context, room=joint_rows.OLD_READ_ROOM)
        fallback = old if held < used else None
    return joined, start, used, fallback


def written_with_fallback(write, prefixes, fallbacks, budgets=None):
    """write(prefixes, budgets, cut) is sl.write_beam or sl.write_sample with its options bound. A prefix whose search
    stopped a text still in the running at the end of the model's context (`cut`) and that has a fallback prefix
    (fallbacks[k], else None) is written again from it, and that search replaces its own: no answer is lost to the room
    silently. (found per prefix, fell back per prefix, cut without a fallback per prefix)."""
    cut = []
    found = list(write(prefixes, budgets, cut))
    again = [k for k, (c, back) in enumerate(zip(cut, fallbacks)) if c and back is not None]
    if again:
        redo = write([fallbacks[k] for k in again], [budgets[k] for k in again] if budgets is not None else None, None)
        for k, f in zip(again, redo):
            found[k] = f
    fell = [k in again for k in range(len(prefixes))]
    return found, fell, [c and not f for c, f in zip(cut, fell)]


def mass_first(order, fits):
    """The mass gate (--mass-ppm): the candidates whose mass fits a measured mass in `order`'s order, then the others
    in theirs (none is dropped). fits None: `order` unchanged (gate off, or nothing or everything fits)."""
    order = np.asarray(order)
    return order if fits is None else np.concatenate([order[fits[order]], order[~fits[order]]])


def mass_fits(texts, every, ppm):
    """Per (smiles, text): its mass within `ppm` of a measured neutral mass in `every`. None when the gate moves nothing
    (ppm 0, no text, every text fits, or none does: a mislabelled adduct keeps its list as written)."""
    if not ppm or not texts:
        return None
    masses = [sl.neutral_mass_of(text) for _, text in texts]
    fits = np.asarray([m is not None and any(x and abs(m - x) <= ppm * 1e-6 * x for x in every) for m in masses], bool)
    return fits if fits.any() and not fits.all() else None


def offered(corpus, molecule, names, a):
    """The molecule's acquisitions in the order --joint-order offers them to a prefix (file order by default)."""
    spectra = [int(s) for s in corpus.spectra_of(molecule)]
    if a.joint_order == 'file':
        return spectra
    order = joint_rows.acquisition_order([names[int(corpus.spec['adduct'][s])] for s in spectra], [float(corpus.spec['ce'][s]) for s in spectra], a.joint_order, a.joint or a.acquisitions)
    return [spectra[k] for k in order]


def write2(a, state, model, started):
    """The same reading for a checkpoint fitted on scheme-2 rows (casmi.tokens2, S237): a beam from each acquisition's
    writing prefix (or, with --joint, from one prefix that holds up to three acquisitions, each with all its peaks), the
    written `<formula> SEP SMILES <structure>` read back as formula|SMILES (a text that is not that grammar, or spells an
    atom with characters, is counted and dropped), then every distinct structure ranked by the summed log-probability of
    writing it after each acquisition alone (`ranked`) and by that plus the spectrum's log-probability given the
    structure, both standardised (`ranked_both`). The options that depend on scheme 1's characters are refused."""
    import torch
    from rdkit import Chem, RDLogger
    from casmi import tokens2 as t2
    RDLogger.DisableLog('rdApp.*')
    if (a.heads or a.scaffolds or a.samples or a.offsets or a.sketch or a.budget or a.precursor_only or a.also_free
            or a.self_budget or a.prior or a.force_open or a.open_depth or a.open_place or a.probe or a.write_only or a.trace):
        raise SystemExit('not built for a scheme-2 checkpoint: --heads, --budget, --also-free, --scaffolds, --samples, --offsets, --sketch, '
                         '--precursor-only, --self-budget, --prior, --force-open, --open-depth, --open-place, --probe, --write-only, --trace')
    vocabulary = json.loads(Path(a.vocabulary).read_text())
    names, context = vocabulary['adducts'], state['config']['context']
    corpus, ids = load_queries(a.queries, vocabulary, strict=False)
    wanted = list(range(len(ids)))[:a.limit or None]
    blocks = {}

    def block(s):
        if s not in blocks:
            lo, hi = corpus.peak_offsets[s], corpus.peak_offsets[s + 1]
            adduct = int(corpus.spec['adduct'][s])
            blocks[s] = t2.acquisition(float(corpus.spec['precursor_mz'][s]), adduct, int(corpus.spec['instrument'][s]), float(corpus.spec['ce'][s]), int(corpus.spec['mode'][s]),
                                       names[adduct], corpus.mz[lo:hi], corpus.intensity[lo:hi])
        return blocks[s]

    def measured(s):                                             # from precursor and adduct alone; unknown when the adduct gives none or it is out of range
        mass = sl.measured_mass(float(corpus.spec['precursor_mz'][s]), names[int(corpus.spec['adduct'][s])])
        return mass if mass is not None and t2.mass_pair(mass) is not None else None

    spell_marker, asked = '', {}                                 # --spelling: the marker before MASS in every prefix; molecule index -> {canonical SMILES: the text asked for}
    if a.spelling:
        from casmi import rooted_rows2, rooted_smiles
        spell_marker = rooted_smiles.MARKERS[a.spelling]
    records = {}
    if a.record:                                                 # the fields load_queries leaves out, row for row as it reads them (strict=False keeps aligned nonempty rows)
        from casmi import record2
        import pyarrow.parquet as pq
        if a.joint or a.spelling or getattr(a, 'views', ''):
            raise SystemExit('--record is its own prefix: not with --joint, --spelling or --views')
        raw = pq.read_table(a.queries, columns=['ms2_mzs', 'ms2_normalized_intensities', 'adduct', 'base_peak_intensity', 'collision_energy_orig',
                                                'collision_energy_ev', 'collision_energy_orig_units']).to_pandas()
        raw = raw[[v is not None and w is not None and len(v) > 0 and len(v) == len(w) for v, w in zip(raw.ms2_mzs, raw.ms2_normalized_intensities)]].reset_index(drop=True)

        def record(s):
            if s not in records:
                lo, hi = corpus.peak_offsets[s], corpus.peak_offsets[s + 1]
                records[s] = record2.Acquisition(float(corpus.spec['precursor_mz'][s]), int(corpus.spec['adduct'][s]), int(corpus.spec['instrument'][s]),
                                                 int(corpus.spec['mode'][s]), raw.adduct[s], raw.collision_energy_ev[s], raw.collision_energy_orig[s],
                                                 raw.collision_energy_orig_units[s], raw.base_peak_intensity[s], corpus.mz[lo:hi], corpus.intensity[lo:hi])
            return records[s]
    def scored(i, texts, spectra, own=None):
        """Both directions for molecule i's (smiles, text) candidates over its spectra: summed log P(structure | spectrum),
        summed log P(spectrum | structure), spectrum rows and structure rows each got. own: own and supplied rows are
        scored in separate batches (production_merge.score_partitioned)."""
        total, forward, seen, told = np.zeros(len(texts)), np.zeros(len(texts)), np.zeros(len(texts), int), np.zeros(len(texts), int)
        score = lambda rows: sl.row_logprob(model, rows, device=a.device, batch=128)
        for direction, target in (('structure', total), ('spectrum', forward)):
            rows, owner = [], []
            for k, (smiles, text) in enumerate(texts):
                for s in spectra:
                    if a.record and direction == 'structure':
                        made = record2.row(text, [record(s)], measured(s), context=context) if record(s).n else None
                        made = (np.asarray(made[0], np.int16), made[1]) if made is not None else None
                    else:
                        made = t2.p2s_row(asked.get(i, {}).get(smiles, text), [block(s)], measured(s)) if direction == 'structure' else t2.s2p_row(text, block(s))
                    if made is not None and spell_marker and direction == 'structure':
                        made = rooted_rows2.mark_row(made[0], made[1], spell_marker)
                    if made is not None:
                        rows.append(made); owner.append(k)
            if rows:
                np.add.at(target, np.asarray(owner), score(rows) if own is None else score_partitioned(rows, owner, own, score))
                np.add.at(seen if direction == 'spectrum' else told, np.asarray(owner), 1)
        return total, forward, seen, told

    if a.score_pool:
        if a.record or a.spelling:
            raise SystemExit('--score-pool scores canonical single-acquisition rows: not with --record or --spelling')
        given, out, unscorable, scoring = json.loads(Path(a.score_pool).read_text()), {}, 0, time.time()
        for i in wanted:
            pool = given.get(ids[i])
            if not pool:
                continue
            spectra = [s for s in corpus.spectra_of(i) if block(s) is not None]
            texts, at = [], []
            for k, smiles in enumerate(pool['smiles']):
                mol = Chem.MolFromSmiles(smiles)
                flat = Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else ''
                text = sl.structure_text(flat, 'smiles:formula') if flat else None
                if text and t2.structure_tokens(text) is not None:
                    texts.append((flat, text)); at.append(k)
            unscorable += len(pool['smiles']) - len(at)
            own = np.asarray([bool(pool['own'][k]) for k in at], bool) if 'own' in pool else None
            total, forward, seen, told = scored(i, texts, spectra, own)
            put = lambda v, cast: [None] * len(pool['smiles']) if not at else [dict(zip(at, (cast(x) for x in v))).get(k) for k in range(len(pool['smiles']))]
            out[ids[i]] = dict(total=put(total, float), forward=put(forward, float), told=put(told, int), seen=put(seen, int), spectra=len(spectra))
        summary = dict(molecules=len(out), score_pool=a.score_pool, candidates=sum(len(given[m]['smiles']) for m in out), unscorable=unscorable,
                       structure='smiles:formula', scheme=2, scoring_seconds=round(time.time() - scoring, 1), seconds=round(time.time() - started))
        Path(a.out).write_text(json.dumps(dict(summary=summary, molecules=out)))
        print(json.dumps(summary))
        return
    work, joint_used = [], []
    for i in wanted:
        if a.record:
            if a.record_boxes:                                   # the acquisitions --joint N would take, in the same order
                usable = [s for s in offered(corpus, i, names, argparse.Namespace(**{**vars(a), 'joint': a.record_boxes}))[:a.record_boxes] if record(s).n]
            else:
                usable = [s for s in offered(corpus, i, names, a) if record(s).n][:9]
            if usable:
                work.append((i, record2.prefix([record(s) for s in usable], measured(usable[0]), context=context)))
                joint_used.append(len(usable))
            continue
        usable = [s for s in offered(corpus, i, names, a)[:a.joint or a.acquisitions] if block(s) is not None]
        if a.joint and usable:
            used = usable[:t2.MAX_ACQUISITIONS]
            while len(used) > 1 and 2 + sum(len(block(s)) for s in used) + 4 + t2.MAX_STRUCTURE + 3 > context:
                used.pop()
            work.append((i, t2.p2s_prefix([block(s) for s in used], measured(used[0]))))
            joint_used.append(len(used))
        else:
            work += [(i, t2.p2s_prefix([block(s)], measured(s))) for s in usable]
    if spell_marker:                                             # the marker before MASS asks for that spelling
        work = [(i, rooted_rows2.mark_prefix(prefix, spell_marker)) for i, prefix in work if prefix is not None]
    written = {i: {} for i in wanted}
    counts = dict(texts=0, grammar=0, valid=0, canonical=0, formula_kept=0)
    for lo in range(0, len(work), a.group):
        part = work[lo:lo + a.group]
        drawn = t2.write_beam(model, [x[1] for x in part], beams=a.beams, device=a.device)
        if 'cuda' in str(a.device):
            torch.cuda.empty_cache()
        for (i, _), found in zip(part, drawn):
            for _, tokens in found:
                counts['texts'] += 1
                text = t2.written_text(tokens)
                if text is None:
                    continue
                counts['grammar'] += 1
                mol = Chem.MolFromSmiles(text.rsplit('|', 1)[-1])
                if mol is None:
                    continue
                if a.spelling == 'safe' and len(Chem.GetMolFrags(mol)) > 1:     # a fragment spelling left pieces unjoined
                    counts['unjoined'] = counts.get('unjoined', 0) + 1
                    continue
                counts['valid'] += 1
                counts['formula_kept'] += text.split('|', 1)[0] == sl.formula_head(mol)       # did it write the structure of the formula it announced
                smiles = Chem.MolToSmiles(mol, isomericSmiles=False)
                own = sl.structure_text(smiles, 'smiles:formula')
                counts['canonical'] += own == text
                if own and t2.structure_tokens(own) is not None:
                    written[i].setdefault(smiles, own)
                    if spell_marker:                             # the text of this structure the writing-direction pass scores
                        spelled = text if a.spelling == 'random' else own.rpartition('|')[0] + '|' + (rooted_smiles.rooted(smiles, a.spelling) or smiles)
                        asked.setdefault(i, {}).setdefault(smiles, spelled)
                        counts['asked_spelling'] = counts.get('asked_spelling', 0) + (text == spelled)
    out, impossible = {}, 0
    for i in wanted:
        spectra = [s for s in corpus.spectra_of(i) if block(s) is not None]
        if a.dedup == 'key':
            dedup_own(written[i])
        texts = list(written[i].items())
        fits = mass_fits(texts, [measured(s) for s in spectra], a.mass_ppm)      # the mass gate: misfits go behind, none is dropped
        impossible += 0 if fits is None else int((~fits).sum())
        total, forward, seen, told = scored(i, texts, spectra)
        order = mass_first(structure_order(total, told), fits)[:a.keep]
        out[ids[i]] = dict(ranked=[texts[k][0] for k in order], scores=[round(float(total[k]), 3) for k in order], written=len(texts))
        whole = scored_everywhere(told, seen)                    # a structure some spectrum could not be scored under goes last
        if len(texts) > 1 and whole.sum() > 1:
            both = z_fused(total, forward, whole, a.z_weight)
            order = mass_first(np.argsort(-both, kind='stable'), fits)[:a.keep]
            out[ids[i]].update(ranked_both=[texts[k][0] for k in order], forward=[round(float(forward[k]), 3) for k in order])
    summary = dict(molecules=len(out), prefixes=len(work), beams=a.beams, structure='smiles:formula', scheme=2, **counts, **(dict(anchor=a.anchor) if a.anchor != 'off' else {}), **(dict(dedup=a.dedup) if a.dedup != 'off' else {}), **(dict(z_weight=a.z_weight) if a.z_weight != 1 else {}), **(dict(spelling=a.spelling, marker=spell_marker) if a.spelling else {}),
                   mean_distinct_structures=round(float(np.mean([v['written'] for v in out.values()])), 2) if out else 0.,
                   **(dict(mass_ppm=a.mass_ppm, mass_gate='misfits behind', structures_moved_behind_for_mass=impossible) if a.mass_ppm else {}),
                   **(dict(joint=a.joint, joint_order=a.joint_order, molecules_written_jointly=len(joint_used), mean_acquisitions_in_a_joint_prefix=round(float(np.mean(joint_used)), 2) if joint_used else 0.) if a.joint else {}),
                   seconds=round(time.time() - started))
    Path(a.out).write_text(json.dumps(dict(summary=summary, molecules=out)))
    print(json.dumps(summary))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--queries', required=True)
    p.add_argument('--vocabulary', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--beams', type=int, default=16)
    p.add_argument('--group-by-code', type=int, default=0, help='latent1 (S301), a plan checkpoint: at most this many beams of a prompt take any one level-1 scaffold code token (casmi.plan_tokens CODE1_*); diversity only, the codes stay soft. 0: off')
    p.add_argument('--acquisitions', type=int, default=2)
    p.add_argument('--group', type=int, default=8, help='prefixes searched together')
    p.add_argument('--samples', type=int, default=0, help='draw this many texts per prefix at --temperature instead of a beam search (0: beam)')
    p.add_argument('--temperature', type=float, default=1.)
    p.add_argument('--limit', type=int, default=0, help='this many molecules (0: all)')
    p.add_argument('--keep', type=int, default=64)
    p.add_argument('--precursor-only', action='store_true', help='control: every spectrum is replaced by its precursor peak alone, so the model has the mass and the conditions and no fragment')
    p.add_argument('--heads', type=int, default=0, help='formula-first rows: write under each of this many enumerated formulas, best by the model (0: the beam writes the formula too)')
    p.add_argument('--ppm', type=float, default=10., help='with --heads: mass window of the enumerated formulas')
    p.add_argument('--self-budget', action='store_true', help='a beam that writes its formula head itself can then only place the heavy atoms of the head each text announced (casmi.formula_budget.Head); a finished text whose formula still differs from its head (hydrogens) is dropped and counted (dropped_for_formula)')
    p.add_argument('--budget', action='store_true', help='with --heads, --force-open or --open-depth: the beam can only place the heavy atoms of its head (casmi.formula_budget), after a forced opening what the opening left of them')
    p.add_argument('--head-beams', type=int, default=0, help='with --heads: beams under each head (0: --beams)')
    p.add_argument('--scaffolds', type=int, default=0, help='scaffold-first rows (S223): per acquisition the beam first writes this many distinct formula-and-scaffold heads, then structures under each (0: one beam writes everything)')
    p.add_argument('--scaffold-beams', type=int, default=32, help='with --scaffolds: width of the beam that writes the heads')
    p.add_argument('--also-free', action='store_true', help='with --heads: the plain beam (it writes its own head) runs as well and both sets of structures are ranked together')
    p.add_argument('--mass-ppm', type=float, default=0., help='the mass gate: written structures whose exact mass is further than this from every measured neutral mass of the molecule go behind every one that fits, each group in its ranked order; none is dropped (0: off); a molecule where nothing fits keeps its list')
    p.add_argument('--joint', type=joint_count, default=0, help='joint rows (S230): one beam from a prefix that holds the first N acquisitions of the molecule together instead of a beam from each of --acquisitions; needs a checkpoint fitted on joint rows. A molecule with one acquisition is written from as usual. Ranking is unchanged (every acquisition on its own, both directions). '
                   '"all": all-spectra rows (S283, long10): up to nine acquisitions in --joint-order, FULL by default (needs the long context), --joint-compact for COMPACT')
    p.add_argument('--joint-peaks', type=int, default=48, help='with --joint: most peaks an acquisition keeps in the joint prefix')
    p.add_argument('--joint-room', type=int, default=joint_rows.READ_ROOM, help='with --joint N (scheme 1): tokens the joint prefix leaves for the structure (160; the fitted joint rows leave none, the readers before Nov 17 2026 left 257, which dropped the third acquisition of a quarter of c3a\'s three-acquisition molecules). '
                   'A molecule whose prefix then holds more acquisitions than with 257 and whose beam reaches the end of the context with a text still in the running is written again from the 257 prefix (summary: joint_fell_back). 257 reads as before')
    p.add_argument('--joint-compact', action='store_true', help='with --joint all: COMPACT prefixes (every acquisition cut to one even peak cap, most intense first, so that the prefix and the longest structure fit --joint-compact-context), as the COMPACT half of the fitted views')
    p.add_argument('--prompt-context', type=int, default=0, help='scheme 1: read as a model of this context (0: the checkpoint\'s): joint and all-spectra prompts are budgeted to it and writing stops at its end, as it did there; 654 reads a long10 checkpoint (context 1,664) in long9\'s form (Astra\'s final review, finding 5)')
    p.add_argument('--joint-compact-context', type=int, default=joint_rows.COMPACT_CONTEXT, help='with --joint-compact: the row length a COMPACT row fits (654, as fitted)')
    p.add_argument('--descriptions', default='', help='S271 / S272: a declared checkpoint fitted with description boxes: the folder of the cross-fitted formula dictionaries (dictionary-0.npz is read); every spectrum-first prefix gets the boxes casmi.description_boxes.scheme1_boxes makes from it, as in training')
    p.add_argument('--floor', type=float, default=None, help='scheme 1: the queries\' intensity floor (share of the base peak) instead of the one the checkpoint\'s rows were built with (S269)')
    p.add_argument('--mz-grid', default=None, help="S294: every m/z value of every prefix and scored row on a measured-noise grid (casmi.mz_grid spec, or 'none'); default: the grid the checkpoint was fitted with (its args), none when it had none")
    p.add_argument('--joint-order', choices=joint_rows.ORDERS, default='file', help='which acquisitions a prefix takes when a molecule has more than it holds (casmi.joint_rows.acquisition_order): file order, plain single-molecule ions first, or those spread over collision energies')
    p.add_argument('--views', default='', help='with --joint N: several prefixes a molecule instead of one, each with its own beam, their structures merged into one pool before ranking (casmi.joint_rows.view_sets). Comma list of polar, energy, monomer, file (the first N acquisitions under that order), disjoint (the next N under the polar order) and single (single acquisitions). Two views over the same acquisitions are read once')
    p.add_argument('--view-singles', type=int, default=2, help='with --views single: this many single-acquisition prefixes')
    p.add_argument('--view-pairs', type=int, default=3, help='with --views pair: every pair among this many acquisitions (polar order)')
    p.add_argument('--dump-hidden', default='', help='probe data only: per read prompt, the state the first written token is read from and the final states averaged over its input block, saved as an npz (ids, views, last, pooled); nothing is written or ranked')
    p.add_argument('--write-only', action='store_true', help='supply measurement: write, pool and store every distinct structure with its best writing score and the prefixes that wrote it, without ranking (ranked = writing-score order)')
    p.add_argument('--probe', default='', help='evaluation only: a CSV molecule_id,smiles of true structures. Per read prefix, stores what the beam would have summed for the true structure, token by token, beside the scores of the texts it finished (casmi.supply_probe). Never used to write or rank')
    p.add_argument('--force-open', default='', help='evaluation only (an oracle): a CSV molecule_id,smiles; the beam is given the formula and the first --force-depth characters of that SMILES and writes the rest. The raw texts it finished are stored')
    p.add_argument('--force-depth', type=float, default=4., help='with --force-open: characters of the SMILES that are given (below 1: that share of its length; 0: the true formula alone, with --budget the ceiling of a budgeted beam)')
    p.add_argument('--open-depth', type=int, default=0, help='stratified beam, with --heads: under each formula head, a separate beam (--head-beams wide) under each of the --open-count likeliest openings of this many characters (casmi.open_beam); 0: one beam under the head')
    p.add_argument('--open-place', type=int, default=0, help='with --force-open: also record where the given opening stands among this many of the model\'s likeliest openings of the same depth (opening_place; absent from them: null)')
    p.add_argument('--open-count', type=int, default=16, help='with --open-depth: openings a formula head')
    p.add_argument('--probe-spellings', type=int, default=0, help='with --probe: also score this many other valid spellings of the true structure (RDKit random SMILES under the same formula head) under each prefix and store their summed scores')
    p.add_argument('--prior', action='store_true', help='with --heads or --force-open: the structures under a formula head are written from the structure-only row form (the mass and the formula, no spectrum: the [M+H]+ precursor peak alone, instrument and energy unknown, as tools/build_structure_rows.py fits it); the heads are still chosen with the spectra and everything written is ranked by the spectra as always')
    p.add_argument('--sample-rows', type=int, default=256, help='with --samples: texts open at once on the card')
    p.add_argument('--only', default='', help='a file of molecule ids, one a line: only these are read')
    p.add_argument('--top-p', type=float, default=1., help='with --samples: nucleus sampling, draw among the likeliest tokens that hold this share of the probability (1: all)')
    p.add_argument('--trigger', type=int, default=0, help='with --views: read the first N prefixes of a molecule; the rest only when the first structures those wrote differ (0: every prefix)')
    p.add_argument('--forward', action='store_true', help='also score the spectrum given each structure (the ranking direction) and write ranked_both, '
                   'whatever direction the checkpoint\'s main rows were fitted on (format 3 checkpoints skip it by default)')
    p.add_argument('--fuse', choices=('z', 'fixed'), default='z', help='how the two ranking directions are added. z: each as a z-score over the molecule\'s own list (the scale then depends on what the list holds). fixed: mean log-probability per scored token of each direction, the spectrum-given-structure one times --fuse-weight; nothing depends on the list')
    p.add_argument('--fuse-weight', type=float, default=FUSE_WEIGHT, help='with --fuse fixed: weight of the spectrum-given-structure direction')
    p.add_argument('--gate', action='store_true', help='validity gate: a finished text whose SMILES does not parse takes no finished place in the beam')
    p.add_argument('--mix', action='store_true', help='mixed writer (sl.write_mixed): a protected beam of --mix-beams, --mix-lanes restart beams of --mix-lane-width under openings of --mix-depth characters the protected beam did not begin with, and --mix-samples draws at --mix-temperature')
    p.add_argument('--mix-beams', type=int, default=64)
    p.add_argument('--mix-lanes', type=int, default=2)
    p.add_argument('--mix-lane-width', type=int, default=12)
    p.add_argument('--mix-depth', type=int, default=3)
    p.add_argument('--mix-samples', type=int, default=24)
    p.add_argument('--mix-temperature', type=float, default=1.05)
    p.add_argument('--mix-placebo', type=int, default=0, help='with --mix: lanes take a random choice (this seed) among the openings instead of the likeliest (a placebo of matched width)')
    p.add_argument('--lookahead', type=int, default=0, help='steered beam: rank the likeliest beams + --lookahead-extra candidates by their log-probability plus that of their K greedy next tokens (0: off)')
    p.add_argument('--lookahead-extra', type=int, default=64)
    p.add_argument('--lookahead-every', type=int, default=1, help='with --lookahead: steer every N steps only')
    p.add_argument('--lookahead-start', type=int, default=0, help='with --lookahead: steer from this step on')
    p.add_argument('--lookahead-shuffle', type=int, default=0, help='placebo: permute the lookahead among the candidates (this seed)')
    p.add_argument('--lookahead-stats', help='evaluation only: write per steered step (step, kept spread, cut-to-worst gap, bonus SD, bonus range, swaps) here')
    p.add_argument('--value-head', default='', help='steered beam: an npz completion-value head (A, w, b; supply/train_value_head.py); candidates ranked by log-probability + --value-lambda * log v')
    p.add_argument('--value-lambda', type=float, default=1.)
    p.add_argument('--value-extra', type=int, default=128)
    p.add_argument('--value-shuffle', type=int, default=0, help='placebo: permute the value bonus among the candidates (this seed)')
    p.add_argument('--value-data', default='', help='training data for a completion-value head: per sampled kept text of the beam its parent state, token and whether it has a returned descendant that parses (npz)')
    p.add_argument('--anchor', choices=('off', 'own', 'pool'), default='off', help='measured forward-row coverage: own reference or whole pool (off: legacy)')
    p.add_argument('--score-batches', choices=('mixed', 'isolated'), default='mixed', help='isolated: separate own and donor-only model scoring batches (requires --anchor own)')
    p.add_argument('--dedup', choices=('off', 'key'), default='off', help='dedup by the contest metric key before scoring and extra-depth')
    p.add_argument('--z-weight', type=float, default=None, help='with --fuse z: weight of the spectrum-given-structure z-score (standalone default 1; kernel uses CASMI_Z_WEIGHT)')
    p.add_argument('--trace', default='', help='evaluation only: a CSV molecule_id,smiles of true structures. The beam follows the true structure\'s text '
                   '(canonical spelling) through its search and stores where it left (sl.write_beam follow): fate, step, rank and margin. Never used to write or rank')
    p.add_argument('--trace-prompt', action='store_true', help='with --trace, training-split molecules only (beam-search-optimisation data): '
                   'also store, for a pruned true text, the beam prompt tokens, the true text tokens and the kept rows as tokens at the pruning step')
    p.add_argument('--pool', action='store_true', help='also store every pooled structure with its raw scores, token counts, mass deviation and the views that wrote it (always with --views, --extra or --fuse fixed)')
    p.add_argument('--score-pool', default='', help='scheme 2, no beam: score the structures a JSON file gives each molecule ({molecule_id: {"smiles": [...], "own": [true|false, ...]}}) '
                   'in both directions exactly as the ranking passes score written ones, own and supplied (own false) rows in separate batches, and store per molecule the raw sums '
                   'and row counts in the given order (null: not scorable by this vocabulary)')
    p.add_argument('--extra', nargs='*', default=[], help='files of other readings (other checkpoints, other settings): their structures join each molecule\'s pool before this checkpoint ranks it')
    p.add_argument('--extra-depth', type=int, default=64, help='with --extra: this many structures of each file a molecule')
    p.add_argument('--part', default='', help='K:N reads the molecules whose index is K modulo N (a reading split over several jobs)')
    p.add_argument('--offsets', action='store_true', help='offset rows (S231): the prefix carries the precursor-minus-peak offset after every peak; needs a checkpoint fitted on such rows; not with --joint. Ranking is unchanged')
    p.add_argument('--spelling', default='', choices=['', 'heavy', 'heavyfar', 'pathend', 'endgroup', 'random', 'safe'],
                   help='read in another spelling than the canonical one (S256, S257; safe: the fragment spelling, S266): the prefix carries that spelling\'s marker after the peaks (casmi.rooted_smiles.MARKERS; '
                        'random: RND, any spelling), structures are merged by canonical identity as always, the writing scores of one structure\'s spellings under one prefix are '
                        'summed (prefixes still compete by their best), and the writing-direction ranking pass scores the structure in that spelling (random: the text the model '
                        'wrote first for it). Scheme 2: the marker stands before MASS and the ranking is by the scoring passes alone. Needs a checkpoint fitted on rows with '
                        'that marker; without the option nothing changes')
    p.add_argument('--sketch', action='store_true', help='sketch rows (S235): the prefix carries the marker SKT and the model writes formula|sketch|SMILES; needs a checkpoint fitted on such rows; the summary counts texts whose sketch is the sketch of their own SMILES; not with --joint or --offsets')
    p.add_argument('--record-boxes', type=int, default=0, help='with --record: at most this many boxes, the acquisitions --joint N would offer (same order and count, those with a peak); 0: up to nine')
    p.add_argument('--record', action='store_true', help='scheme 2, full-record rows (casmi.record2, S273): one beam a molecule from a prefix of up to nine record boxes (every field, every peak, the weakest cut first under the budget), in --joint-order; ranked as usual, the writing direction scored on single-box record rows; needs a checkpoint fitted on such rows')
    p.add_argument('--shared-prefix', action='store_true', help='scoring passes run the beginning rows share once (a spectrum\'s prompt under every candidate, a candidate\'s structure under every spectrum) and the rest of each row attends to its keys (sl.row_logprob_shared): the same scores up to float rounding, about half the work')
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    a.z_weight = fusion_weight(a.z_weight)
    if a.score_batches == 'isolated' and a.anchor != 'own':
        p.error('--score-batches isolated requires --anchor own')
    if a.anchor != 'off' and (a.fuse != 'z' or a.write_only or a.dump_hidden):
        p.error('--anchor needs z fusion and both scoring passes')
    if a.dedup == 'key':
        from casmi.metric import require_version
        require_version()
        if a.extra_depth < 0:
            p.error('--dedup key needs nonnegative --extra-depth')
    a.joint_all = a.joint == 'all'
    if a.joint_all:                                              # all-spectra rows: up to nine acquisitions, offered in --joint-order
        a.joint = joint_rows.ALL_ACQUISITIONS
        if a.views or a.spelling or a.sketch or a.offsets or a.record:
            raise SystemExit('--joint all builds the fitted all-spectra prefix exactly: not with --views, --spelling, --sketch, --offsets or --record')
    elif a.joint_compact:
        raise SystemExit('--joint-compact needs --joint all')
    if a.offsets and a.joint:
        raise SystemExit('--offsets and --joint are separate row kinds; give one')
    if a.sketch and (a.offsets or a.joint or a.heads):
        raise SystemExit('--sketch is read alone: not with --offsets, --joint or --heads')
    views = [v for v in a.views.split(',') if v]
    if views and (not a.joint or a.heads or a.scaffolds or a.offsets or a.sketch or a.samples):
        raise SystemExit('--views needs --joint and a plain beam: not with --heads, --scaffolds, --offsets, --sketch or --samples')
    if a.trigger and not views:
        raise SystemExit('--trigger needs --views')
    import torch
    from rdkit import Chem, RDLogger
    from casmi import tree_text
    RDLogger.DisableLog('rdApp.*')
    started = time.time()
    state = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    model = sl.build_model(**state['config']).to(a.device).eval()
    if a.prompt_context:                                         # a smaller context than the model's: prompts and writing as for a model of it
        if a.prompt_context > int(state['config']['context']):
            raise SystemExit(f"--prompt-context {a.prompt_context} is beyond the checkpoint's context {state['config']['context']}")
        state['config'] = dict(state['config'], context=a.prompt_context)
        model.config['context'] = a.prompt_context               # the cached writer stops at the end of this context (positions beyond it are never used)
    model.load_state_dict(state['model'])
    group_codes = None
    from casmi import layout_rows
    declared = bool(state['config'].get('vocab')) and int(state['config']['vocab']) == layout_rows.VOCAB   # S272 rows; a latent1 plan checkpoint also records a grown vocab
    if sl.plan_vocabulary(model.embed.weight.shape[0]) and not declared:   # latent1 (S301): every structure written or scored carries its plan before the bar
        from casmi import plan_tokens
        if model.embed.weight.shape[0] != plan_tokens.VOCAB:
            raise SystemExit(f'{a.checkpoint} has {model.embed.weight.shape[0]} tokens; casmi.plan_tokens has {plan_tokens.VOCAB}')
        sl.PLAN_HOOK = plan_tokens.tokens_for
        if a.heads or a.force_open or a.open_depth:
            raise SystemExit('a plan checkpoint writes its plan before the bar: not with --heads, --force-open or --open-depth (they put the bar into the prompt)')
        if a.group_by_code:
            codes = torch.zeros(plan_tokens.VOCAB, dtype=torch.bool, device=a.device)
            codes[plan_tokens.CODE10:plan_tokens.CODE1_ACYCLIC] = True
            group_codes = (codes, a.group_by_code)
        print('plan checkpoint', json.dumps(dict(vocabulary=plan_tokens.VOCAB, group_by_code=a.group_by_code)), flush=True)
    elif a.group_by_code:
        raise SystemExit('--group-by-code needs a plan checkpoint (latent1)')
    args = state['args']
    grid_spec = a.mz_grid if a.mz_grid is not None else (args.get('mz_grid') or '')
    grid = None
    if grid_spec and grid_spec != 'none':
        from casmi import mz_grid
        if state['config'].get('scheme', 1) == 2 or state['config'].get('fine') or state['config'].get('notes'):
            raise SystemExit('--mz-grid is built for scheme-1 thousandths rows without isotope notes')
        grid = mz_grid.parse(grid_spec)
    on_grid = (lambda prefixes: mz_grid.bin_prefixes(list(prefixes), grid)) if grid else (lambda prefixes: prefixes)
    if state['config'].get('scheme', 1) == 2:                    # casmi.tokens2 rows (S237): their own prefixes, beam and row builders
        if a.anchor != 'off':
            raise SystemExit('--anchor measured modes require scheme-1 raw pool export; scheme 2 is not audited')
        if views or a.extra or a.pool or a.fuse != 'z' or a.part or a.joint_all:
            raise SystemExit('not built for a scheme-2 checkpoint: --views, --trigger, --extra, --pool, --fuse fixed, --part, --joint all')
        return write2(a, state, model, started)
    if a.score_pool:
        raise SystemExit('--score-pool is built for scheme-2 checkpoints')
    if args.get('format', 1) != 3 and not (args.get('stream') or args.get('unlabelled')):      # a shared model has them as a further stream
        raise SystemExit('the checkpoint was not fitted on spectrum-first rows')
    shared = args.get('format', 1) == 2 or a.forward             # its main rows score a spectrum given a structure, or --forward asks for that direction
    if a.anchor != 'off' and not shared:
        raise SystemExit('--anchor needs forward scoring (--forward or a shared checkpoint)')
    max_peaks, floor, form = args.get('max_peaks', sl.MAX_PEAKS), args.get('floor', sl.FLOOR), args.get('structure', 'smiles')
    if a.floor is not None:                                      # S269: read the queries under another intensity floor than the fit's rows
        floor = a.floor
    layout = None
    if a.descriptions and not declared:
        raise SystemExit('--descriptions reads a declared checkpoint (S272) fitted with description boxes')
    if declared:                                                # S272: a checkpoint fitted on declared rows reads and scores declared rows
        if a.heads or a.prior or a.scaffolds or a.force_open or a.offsets or a.sketch or a.spelling or a.open_depth:
            raise SystemExit('declared rows: not built with --heads, --prior, --scaffolds, --force-open, --offsets, --sketch, --spelling, --open-depth')
        context_of = int(state['config']['context'])
        missed = dict(prefix=0, scoring=0)
        described, boxes_of_prefix = None, {}
        if a.descriptions:
            from casmi import description_boxes
            from casmi.formula_dictionary import FormulaDictionary
            described = FormulaDictionary.load(str(Path(a.descriptions) / 'dictionary-0.npz'))
            missed['boxed_prefixes'] = 0

        def boxes(tokens, start):
            """The description boxes of a spectrum-first prefix (the same function the training rows used), cached."""
            if described is None:
                return ()
            key = np.asarray(tokens[:start]).tobytes()
            if key not in boxes_of_prefix:
                boxes_of_prefix[key] = description_boxes.scheme1_boxes(np.asarray(tokens[:start]), vocabulary['adducts'], described)
                missed['boxed_prefixes'] += bool(boxes_of_prefix[key])
            return boxes_of_prefix[key]

        def layout(made, fmt, prefix=False):
            """The declared form of a row as built (or of a prefix: nothing after `start`); None when it cannot fit."""
            if made is None:
                return None
            try:
                return layout_rows.wrap(made[0], made[1], fmt, context=None if prefix else context_of, extra=boxes(made[0], made[1]) if fmt == 3 else ())
            except layout_rows.Unparsed:
                missed['prefix' if prefix else 'scoring'] += 1
                return None
    fine, notes = bool(state['config'].get('fine', False)), bool(state['config'].get('notes', False))

    def score_rows(rows, batch, shared):
        """sl.row_logprob of (tokens, start) rows; with --shared-prefix the rows' first shared[i] tokens, where they are
        equal, run once (sl.row_logprob_shared: the same sums up to float rounding)."""
        if grid:                                                 # S294: the rows as the fit saw them; a shared length moves with its row
            rows, removed = mz_grid.bin_rows(rows, grid)
            shared = [sh - removed(i, sh) for i, sh in enumerate(shared)]
        if a.shared_prefix and layout is None:
            return sl.row_logprob_shared(model, rows, shared, device=a.device)
        return sl.row_logprob(model, rows, device=a.device, batch=batch)
    vocabulary = json.loads(Path(a.vocabulary).read_text())
    corpus, ids = load_queries(a.queries, vocabulary, strict=False)
    wanted = list(range(len(ids)))[:a.limit or None]
    if a.part:
        k, n = (int(x) for x in a.part.split(':'))
        wanted = [i for i in wanted if i % n == k]
    if a.only:
        only = set(Path(a.only).read_text().split())
        wanted = [i for i in wanted if ids[i] in only]

    spell_marker, asked = '', {}                                 # --spelling: the marker in every prefix; molecule index -> {canonical SMILES: the text asked for}
    if a.spelling:
        from casmi import rooted_smiles
        if a.sketch or form != 'smiles:formula':
            raise SystemExit('--spelling reads formula|SMILES checkpoints, not with --sketch')
        spell_marker = rooted_smiles.MARKERS[a.spelling]

    peaks_of = {}                                                # (spectrum, row order) -> its peak tokens, made once (a scoring pass asks for them per candidate)

    def spectrum_peaks(s, side, mz, intensity):
        if (s, side) not in peaks_of:
            peaks_of[(s, side)] = sl.peak_tokens(mz, intensity, max_peaks=max_peaks, floor=floor, fine=fine, notes=sl.isotope_notes(mz, intensity)[side] if notes else None)
        return peaks_of[(s, side)]

    def row(text, s, marker=''):
        lo, hi = corpus.peak_offsets[s], corpus.peak_offsets[s + 1]
        precursor, adduct = float(corpus.spec['precursor_mz'][s]), int(corpus.spec['adduct'][s])
        mz, intensity = (np.asarray([precursor]), np.asarray([1.])) if a.precursor_only else (corpus.mz[lo:hi], corpus.intensity[lo:hi])
        return sl.encode3(text, sl.measured_mass(precursor, vocabulary['adducts'][adduct]), precursor, adduct, int(corpus.spec['instrument'][s]), float(corpus.spec['ce'][s]),
                          mz, intensity, max_peaks=max_peaks, floor=floor, fine=fine, notes=notes, marker=marker, peaks=spectrum_peaks(s, 0, mz, intensity))

    def prior(i):
        """The structure-only row's prefix for a molecule: its measured mass as an [M+H]+ precursor peak alone, instrument and energy unknown."""
        s = offered(corpus, i, vocabulary['adducts'], a)[0]
        measured = sl.measured_mass(float(corpus.spec['precursor_mz'][s]), vocabulary['adducts'][int(corpus.spec['adduct'][s])])
        made = sl.encode3('C', measured, measured + PROTON, vocabulary['adducts'].index('[M+H]+'), None, float('nan'), [measured + PROTON], [1.])
        if made is None:
            raise SystemExit(f'--prior: the mass of {ids[i]} cannot be written')
        return np.asarray(made[0][:made[1]])

    joint_used, offsets_used = [], [0, 0]
    all_counts = dict(acquisitions_offered=0, acquisitions_dropped=0, blocks=0, blocks_cut_below_full=0, peaks_full=0, peaks_kept=0)   # --joint all
    joint_counts = dict(beyond_old_room=0, fell_back=0, cut_without_fallback=0)   # --joint N: prefixes that hold more than the old room let them; searches redone from the old prefix
    fallback = {}                                                # (molecule index, prefix bytes) -> the same molecule's prefix with the old room (joint_prefix)

    def marked(tokens):
        """The marker after the peaks asks for a spelling (--spelling)."""
        if not spell_marker:
            return tokens
        return np.concatenate([np.asarray(tokens)[:-3], np.asarray([sl.BYTE0 + ord(c) - 32 for c in spell_marker], np.asarray(tokens).dtype), np.asarray(tokens)[-3:]])

    def declared(tokens):
        return layout((np.asarray(tokens), len(tokens)), 3, prefix=True)[0]
    work, masses = [], {i: [] for i in wanted}                   # (molecule index, prefix tokens, formula head or None)
    view_of, view_place = {}, {}                                 # (molecule index, prefix bytes) -> the view's name, and its place among the molecule's prefixes
    for i in wanted:
        if views:                                                # several prefixes, each over its own acquisitions
            mine = [int(s) for s in corpus.spectra_of(i)]
            sets = [(name, [mine[k] for k in index]) for name, index in joint_rows.view_sets(
                [vocabulary['adducts'][int(corpus.spec['adduct'][s])] for s in mine], [float(corpus.spec['ce'][s]) for s in mine], views, a.joint, a.view_singles, a.view_pairs)]
        else:
            sets = [('', offered(corpus, i, vocabulary['adducts'], a)[:a.joint or a.acquisitions])]
        placed = 0
        for name, chosen in sets:
            prefixes = []
            for s in chosen:
                made = row('C', s, sketch_rows.MARKER if a.sketch else '')
                if made is not None:
                    prefixes.append((made[0][:made[1]], made[1]))
                    masses[i].append(sl.measured_mass(float(corpus.spec['precursor_mz'][s]), vocabulary['adducts'][int(corpus.spec['adduct'][s])]))
            if a.offsets:                                        # the offset from the precursor beside every peak (S231)
                for k, (tokens, start) in enumerate(prefixes):
                    made = offset_rows.with_offsets(tokens, start, context=state['config']['context'], room=sl.MAX_STRUCTURE + 1)
                    offsets_used[made is not None] += 1
                    if made is not None:                         # a prefix too long for its offsets is written from as it is
                        prefixes[k] = made
            if a.joint_all and len(prefixes) > 1:                # one all-spectra prefix, as the fitted views (S283)
                full = [min(a.joint_peaks, (int(start) - 3 - joint_rows.HEAD) // 3) for _, start in prefixes]
                joined, start, used, kept = all_prefix(prefixes, state['config']['context'], a.joint_compact, a.joint_peaks, a.joint_compact_context)
                prefixes, joint_used = [(joined, start)], joint_used + [used]
                all_counts['acquisitions_offered'] += len(full); all_counts['acquisitions_dropped'] += len(full) - used; all_counts['blocks'] += used
                all_counts['blocks_cut_below_full'] += sum(k < f for k, f in zip(kept, full)); all_counts['peaks_full'] += sum(full[:used]); all_counts['peaks_kept'] += sum(kept)
            back = None                                          # the prefix with the old room, when it holds fewer acquisitions
            if a.joint and not a.joint_all and len(prefixes) > 1:    # one prefix that holds them together (S230)
                joined, start, used, back = joint_prefix(prefixes, a.joint_peaks, state['config']['context'], a.joint_room)
                prefixes, joint_used = [(joined, start)], joint_used + [used]
                joint_counts['beyond_old_room'] += back is not None
            for tokens, _ in prefixes:
                tokens = marked(tokens)
                if views:
                    key = (i, np.asarray(tokens).tobytes())
                    if key in view_of:                           # two views that end in the same prefix (a block dropped for room): one beam
                        continue
                    view_of[key], view_place[key], placed = name, placed, placed + 1
                if layout is not None:                           # the declared prefix: the same acquisitions as the legacy one, 10 tokens longer
                    tokens = declared(tokens)
                if back is not None:
                    fallback[(i, np.asarray(tokens).tobytes())] = declared(marked(back)) if layout is not None else marked(back)
                work.append((i, tokens, None))
    plain_work = list(work)                                      # the prefixes before any head is appended (the probe reads these)
    follow_of = {}                                               # --trace: prefix bytes -> the true text the beam follows (evaluation only)
    if a.trace:
        if a.samples or a.heads or a.open_depth or a.force_open or a.mix:
            raise SystemExit('--trace follows a plain beam: not with --samples, --heads, --open-depth, --force-open or --mix')
        import csv
        truth = {r['molecule_id']: r['smiles'] for r in csv.DictReader(open(a.trace))}
        for i, prefix, _ in plain_work:
            mol = Chem.MolFromSmiles(truth.get(ids[i], '') or '')
            own = sl.structure_text(Chem.MolToSmiles(mol, isomericSmiles=False), form) if mol is not None else None
            made = next((m for m in (row(own, s) for s in corpus.spectra_of(i)) if m is not None), None) if own else None
            follow_of[np.asarray(prefix).tobytes()] = None if made is None else dict(
                tokens=(np.asarray(made[0][made[1]:]).astype(np.int64) & sl.TOKEN_MASK), text=own, molecule=i)
    heads = {}                                                   # molecule index -> the formula heads it writes under, best first
    if a.heads:
        if not form.endswith(':formula') or (a.budget and form != 'smiles:formula'):
            raise SystemExit('--heads needs a checkpoint fitted on formula-first rows (and --budget rows without a scaffold part)')
        from casmi.formula_enumeration import enumerate_formulas
        symbols = {1: 'H', 6: 'C', 7: 'N', 8: 'O', 9: 'F', 15: 'P', 16: 'S', 17: 'Cl', 35: 'Br', 53: 'I'}
        later = sorted((z for z in symbols if z not in (1, 6)), key=symbols.get)
        prefixes, enumerated, staged = {i: [x[1] for x in work if x[0] == i] for i in wanted}, [], (list(work) if a.also_free else [])
        for i in wanted:
            texts = {}
            for mass in masses[i]:
                for counted in enumerate_formulas(mass, ppm=a.ppm, limit=2000):
                    texts.setdefault(''.join(f'{symbols[z]}{counted[z]}' for z in [6, 1] + later if counted[z]))
            texts = list(texts)
            enumerated.append(len(texts))
            if not texts:                                        # no formula passes the rules: the beam writes the head itself
                staged += [] if a.also_free else [x for x in work if x[0] == i]
                continue
            tails = [np.asarray(sl.structure_tokens(t + '|')) for t in texts]
            rows = [(np.concatenate([prefix, tail.astype(prefix.dtype)]), len(prefix)) for prefix in prefixes[i] for tail in tails]
            total = score_rows(rows, 256, [r[1] for r in rows]).reshape(len(prefixes[i]), len(texts)).sum(0)
            best = np.argsort(-total, kind='stable')[:a.heads]
            heads[i] = [texts[k] for k in best]
            staged += [(i, np.concatenate([prefix, tails[k].astype(prefix.dtype)]), texts[k]) for prefix in ([prior(i)] if a.prior else prefixes[i]) for k in best]
            for prefix in ([] if a.prior else prefixes[i]):     # a head after a joint prefix falls back with it
                back = fallback.get((i, np.asarray(prefix).tobytes()))
                if back is not None:
                    for k in best:
                        fallback[(i, np.concatenate([prefix, tails[k].astype(prefix.dtype)]).tobytes())] = np.concatenate([back, tails[k].astype(back.dtype)])
        work = staged
    if a.scaffolds:                                              # S223 rows: first several formula-and-scaffold heads per acquisition, then a beam under each
        if form != 'smiles:scaffold:formula' or a.heads:
            raise SystemExit('--scaffolds needs a checkpoint fitted on scaffold-first rows, without --heads')
        staged = list(work) if a.also_free else []
        for lo in range(0, len(work), a.group):
            part = work[lo:lo + a.group]
            for (i, prefix, _), found in zip(part, sl.write_beam(model, on_grid([x[1] for x in part]), beams=a.scaffold_beams, numbers=True, device=a.device, stop_bars=2, max_new=96)):
                seen = set()
                for _, tokens in found:
                    head = sl.text_of(tokens)
                    if head and head not in seen and len(seen) < a.scaffolds:
                        seen.add(head)
                        staged.append((i, np.concatenate([prefix, np.asarray(tokens, prefix.dtype)]), head[:-1]))
                heads.setdefault(i, []).extend(h[:-1] for h in seen)
        work = staged
    if a.force_open:                                             # evaluation only (an oracle): the first characters of a given SMILES are forced
        import csv
        true_place = {}
        given = {r['molecule_id']: r['smiles'] for r in csv.DictReader(open(a.force_open))}
        staged = list(work) if a.also_free else []
        for i, prefix, _ in ([(i, prior(i), None) for i in wanted] if a.prior else plain_work):
            mol = Chem.MolFromSmiles(given.get(ids[i], '') or '')
            own = sl.structure_text(Chem.MolToSmiles(mol, isomericSmiles=False), form) if mol is not None else None
            if not own:
                continue
            head, _, smiles = own.rpartition('|')
            m = int(a.force_depth) if a.force_depth >= 1 or a.force_depth == 0 else max(1, int(np.ceil(a.force_depth * len(smiles))))   # 0: the formula alone
            opening = (head + '|' if head else '') + smiles[:m]
            tokens = sl.structure_tokens(opening)
            if tokens is not None:
                staged.append((i, np.concatenate([np.asarray(prefix), np.asarray(tokens, np.asarray(prefix).dtype)]), '\x00' + opening))
                if a.open_place and m:                           # where the true opening stands among the model's own likeliest
                    from casmi import open_beam
                    bar = len(sl.structure_tokens(head + '|')) if head else 0
                    true_place[i] = open_beam.place(model, np.concatenate([np.asarray(on_grid([prefix])[0], np.asarray(prefix).dtype), np.asarray(tokens[:bar], np.asarray(prefix).dtype)]), tokens[bar:], a.open_place, device=a.device)
        work = staged
    if a.open_depth:                                             # a stratified beam: one beam under each of the model's likeliest openings
        if not a.heads:
            raise SystemExit('--open-depth needs --heads (the openings follow a formula head)')
        from casmi import open_beam
        staged = []
        for i, tokens, head in work:
            if head is None or head.startswith('\x00'):          # a free prefix or a forced opening is read as it is
                staged.append((i, tokens, head)); continue
            for _, opening in open_beam.openings(model, on_grid([tokens])[0], a.open_depth, a.open_count, device=a.device):   # chosen on the prefix as written
                staged.append((i, np.concatenate([np.asarray(tokens), np.asarray(opening, np.asarray(tokens).dtype)]), '\x00' + head + '|' + open_beam.spelled(opening)))
        work = staged
    raws = {}                                                    # molecule index -> [(score, raw text)] finished under a forced opening
    written = {i: {} for i in wanted}                            # canonical SMILES -> the text the model wrote for it
    by_view = {i: {} for i in wanted}                            # canonical SMILES -> {view: its place among that prefix's structures}
    firsts = {i: {} for i in wanted}                             # view -> the first structure its prefix wrote (None: nothing valid)
    counts = dict(texts=0, valid=0, canonical=0)
    clock = dict(writing=0., scoring=0., prefixes=0, rows=0)
    pooled = bool(a.pool or views or a.extra or a.fuse == 'fixed' or a.write_only or a.anchor != 'off')   # keep the whole pool with its raw scores and where each structure came from
    wrote = {i: {} for i in wanted}                              # canonical SMILES -> the best summed writing score any prefix gave it
    finished = {}                                                # (molecule index, prefix bytes) -> scores of the texts its search finished (for --probe)
    by_kind = {}                                                 # view -> [prefixes read, seconds of beam search]

    valid_seen = {}

    def valid_text(tokens):                                      # --gate: does a finished text's SMILES parse (a structure whose formula differs from its head still counts)
        key = tuple(int(t) for t in tokens)
        if key not in valid_seen:
            text = sl.text_of(list(key))
            valid_seen[key] = bool(text) and Chem.MolFromSmiles(text.rsplit('|', 1)[-1]) is not None
        return valid_seen[key]

    lookahead = dict(k=a.lookahead, extra=a.lookahead_extra, every=a.lookahead_every, start=a.lookahead_start, shuffle=a.lookahead_shuffle or None) if a.lookahead else None
    if lookahead is not None and a.lookahead_stats:
        lookahead['_stats'] = []
    value_head = None
    if a.value_head:
        z = np.load(a.value_head)
        value_head = dict(A=torch.as_tensor(z['A'], dtype=torch.float32, device=a.device), w=torch.as_tensor(z['w'], dtype=torch.float32, device=a.device),
                          b=torch.as_tensor(float(z['b']), device=a.device), lam=a.value_lambda, extra=a.value_extra, shuffle=a.value_shuffle or None)
    record_of = {}                                               # --value-data: prefix bytes -> the beam's record of that prefix

    def write_from(work):
        began = time.time()
        clock['prefixes'] += len(work)
        work = sorted(work, key=lambda x: x[2] is not None)      # prefixes whose head the beam writes itself first: they allow number tokens
        free = sum(x[2] is None for x in work)
        for lo in [*range(0, free, a.group), *range(free, len(work), a.group)]:
            part = work[lo:min(lo + a.group, free) if lo < free else lo + a.group]
            if a.budget and lo >= free:                             # a given head; after a forced opening ('\x00' + head + '|' + first characters) what is left of it
                budgets = [formula_budget.after(*x[2][1:].split('|', 1)) if x[2].startswith('\x00') else formula_budget.Budget.of(x[2]) for x in part]
            else:                                                   # a head the text writes itself: each text is held to its own
                budgets = [formula_budget.Head()] * len(part) if a.self_budget and lo < free and form == 'smiles:formula' else None
            numbers = lo < free and form.endswith((':masses', ':formula'))
            tick = time.time()
            if a.mix and lo < free:
                write = lambda prefixes, budgets, cut, lo=lo, numbers=numbers: sl.write_mixed(model, on_grid(prefixes), beams=a.mix_beams, lanes=a.mix_lanes, lane_width=a.mix_lane_width,
                                                                                        depth=a.mix_depth, samples=a.mix_samples, temperature=a.mix_temperature, top_p=a.top_p, numbers=numbers,
                                                                                        device=a.device, budgets=budgets, seed=lo + 7919 * a.mix_placebo, placebo=bool(a.mix_placebo),
                                                                                        valid=valid_text if a.gate else None, lane_budget=formula_budget.after if a.self_budget else None)
            elif a.samples:
                write = lambda prefixes, budgets, cut, lo=lo, numbers=numbers: sl.write_sample(model, on_grid(prefixes), samples=a.samples, temperature=a.temperature, numbers=numbers, device=a.device, seed=lo,
                                                                                         top_p=a.top_p, rows=a.sample_rows, budgets=budgets, cut=cut)
            else:
                write = lambda prefixes, budgets, cut, lo=lo, numbers=numbers: sl.write_beam(model, on_grid(prefixes), beams=a.beams if lo < free else a.head_beams or a.beams, numbers=numbers,
                                                                                       device=a.device, budgets=budgets, cut=cut,
                                                                                       follow=[follow_of.get(np.asarray(p).tobytes()) for p in prefixes] if follow_of else None,
                                                                                       valid=valid_text if a.gate else None, lookahead=lookahead, value_head=value_head,
                                                                                       record=[record_of.setdefault(np.asarray(p).tobytes(), dict(valid=valid_text, per_step=8)) for p in prefixes] if a.value_data else None,
                                                                                       group_codes=group_codes)
            drawn, fell, lost = written_with_fallback(write, [x[1] for x in part], [fallback.get((x[0], np.asarray(x[1]).tobytes())) for x in part], budgets)
            joint_counts['fell_back'] += sum(fell); joint_counts['cut_without_fallback'] += sum(lost)
            for x in part:                                           # a group's time is shared equally by its prefixes
                kind = by_kind.setdefault(view_of.get((x[0], np.asarray(x[1]).tobytes()), 'own'), [0, 0.])
                kind[0] += 1; kind[1] += (time.time() - tick) / len(part)
            if 'cuda' in str(a.device):                              # a wide beam's cache is not kept between groups (other jobs share the card)
                torch.cuda.empty_cache()
            for (i, prefix, head), found in zip(part, drawn):
                label, place = view_of.get((i, np.asarray(prefix).tobytes()), 'own'), 0
                here = {}                                            # --spelling: canonical SMILES -> the summed score of its spellings under this prefix
                if pooled:
                    firsts[i].setdefault(label, None)
                if a.probe and head is None:
                    finished[(i, np.asarray(prefix).tobytes())] = [round(float(s), 3) for s, _ in found]
                for score, tokens in found:
                    text = sl.text_of(tokens)
                    if head is not None and head.startswith('\x00'):  # an opening: the head already holds the bar and the first characters
                        text = head[1:] + (text or '')
                        if a.force_open:
                            raws.setdefault(i, []).append((round(float(score), 3), text))
                    elif head is not None and text:
                        text = head + '|' + text
                    counts['texts'] += 1
                    if not text:
                        continue
                    try:
                        mol = Chem.MolFromSmiles(text.rsplit('|', 1)[-1] if form.startswith('smiles') else tree_text.to_smiles(text))
                    except ValueError:
                        mol = None
                    if mol is None:
                        continue
                    if a.spelling == 'safe' and len(Chem.GetMolFrags(mol)) > 1:     # a fragment spelling left pieces unjoined
                        counts['unjoined'] = counts.get('unjoined', 0) + 1
                        continue
                    counts['valid'] += 1
                    if a.sketch:                                       # is the sketch it committed to the sketch of what it then wrote
                        counts['sketch_kept'] = counts.get('sketch_kept', 0) + sketch_rows.consistent(text)
                    if form.endswith(':formula'):                      # did it write the structure of the formula it announced
                        kept = text.split('|', 1)[0] == sl.formula_head(mol)
                        counts['formula_kept'] = counts.get('formula_kept', 0) + kept
                        if form == 'smiles:scaffold:formula':          # and of the scaffold it announced
                            counts['scaffold_kept'] = counts.get('scaffold_kept', 0) + (text.split('|')[1:2] == [sl.scaffold_of(text.rsplit('|', 1)[-1])])
                        if (head is not None or a.self_budget) and not kept:   # under a given head, or a budget of its own head, only the head's structures count
                            counts['dropped_for_formula'] = counts.get('dropped_for_formula', 0) + 1
                            continue
                    smiles = Chem.MolToSmiles(mol, isomericSmiles=False)
                    own = sl.structure_text(smiles, form)
                    counts['canonical'] += own == text
                    if own:
                        written[i].setdefault(smiles, own)
                        if spell_marker:                             # one structure's spellings under one prefix add up
                            here[smiles] = float(np.logaddexp(here.get(smiles, float('-inf')), float(score)))
                            spelled = text if a.spelling == 'random' else own.rpartition('|')[0] + '|' + (rooted_smiles.rooted(smiles, a.spelling) or smiles)
                            asked.setdefault(i, {}).setdefault(smiles, spelled)
                            counts['asked_spelling'] = counts.get('asked_spelling', 0) + (text == spelled)
                        wrote[i][smiles] = max(wrote[i].get(smiles, float('-inf')), here.get(smiles, float(score)))
                        if pooled and label not in by_view[i].setdefault(smiles, {}):    # its place among the distinct structures of this prefix
                            place += 1
                            by_view[i][smiles][label] = place
                            if firsts[i][label] is None:
                                firsts[i][label] = smiles
        clock['writing'] += time.time() - began

    if a.dump_hidden:                                            # probe data: each prompt's states, nothing written
        rows, last, mean, fps = [], [], [], []
        head = getattr(model, 'fingerprint', None)              # latent1: a model with a fingerprint head also gives its own prediction
        for lo in range(0, len(work), a.group):
            part = work[lo:lo + a.group]
            cache = sl._Cache(model, on_grid([x[1] for x in part]), device=a.device, half=True, pooled=True)
            last.append(cache.first_hidden.float().cpu().numpy()); mean.append(cache.pooled.cpu().numpy())
            if head is not None:
                with torch.no_grad():
                    fps.append(torch.sigmoid(head(cache.pooled.to(head.weight.dtype)).float()).cpu().numpy())
            rows += [(ids[x[0]], view_of.get((x[0], np.asarray(x[1]).tobytes()), 'own')) for x in part]
            del cache
        np.savez_compressed(a.dump_hidden, ids=np.array([r[0] for r in rows]), views=np.array([r[1] for r in rows]),
                            last=np.concatenate(last).astype(np.float16), pooled=np.concatenate(mean).astype(np.float16),
                            **(dict(fp=np.concatenate(fps).astype(np.float16)) if fps else {}))
        print(f'dump-hidden: {len(rows)} prompts of {len({r[0] for r in rows})} molecules -> {a.dump_hidden}', flush=True)
        return
    triggered = None
    at = lambda x: view_place.get((x[0], np.asarray(x[1]).tobytes()), 0)
    work = sorted(work, key=at)                                  # prefixes of one kind together (no change without --views)
    if views and a.trigger:                                      # the cheap prefixes first; the others only where those disagree
        write_from([x for x in work if at(x) < a.trigger])
        again = {i for i in wanted if len(set(firsts[i].values())) > 1}
        write_from([x for x in work if at(x) >= a.trigger and x[0] in again])
        triggered = len(again)
    else:
        write_from(work)
    if a.dedup == 'key':
        reps = {i: dedup_own(written[i], by_view[i], wrote[i], firsts[i]) for i in wanted}
    if a.anchor == 'own':
        own_smiles = {i: set(written[i]) for i in wanted}
        for i in wanted:
            if len(own_smiles[i]) < 2:
                raise ValueError(f'{ids[i]}: anchor own needs at least two own candidates')
    for k, path in enumerate(a.extra):                           # structures of other readings join the pool; this checkpoint ranks them all
        other = json.loads(Path(path).read_text())['molecules']
        for i in wanted:
            v = other.get(ids[i]) or {}
            listed = (v.get('pool') or {}).get('smiles') or list(dict.fromkeys((v.get('ranked_both') or []) + (v.get('ranked') or [])))
            if a.dedup == 'key':
                def normalize(smiles):
                    if not isinstance(smiles, str):
                        return None
                    mol = Chem.MolFromSmiles(smiles)
                    if mol is None:
                        return None
                    smiles = Chem.MolToSmiles(mol, isomericSmiles=False)
                    own = sl.structure_text(smiles, form)
                    return (smiles, own) if own else None
                add_extra_keys(written[i], by_view[i], reps[i], listed, f'extra{k}', a.extra_depth, normalize)
                continue
            for rank, smiles in enumerate(listed[:a.extra_depth or None], 1):
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    continue
                smiles = Chem.MolToSmiles(mol, isomericSmiles=False)
                own = sl.structure_text(smiles, form)
                if own:
                    written[i].setdefault(smiles, own)
                    by_view[i].setdefault(smiles, {}).setdefault(f'extra{k}', rank)
    out, impossible = {}, 0
    began = time.time()
    if a.write_only:                                             # supply only: every distinct structure in writing-score order, nothing scored
        for i in wanted:
            order = sorted(written[i], key=lambda s: -wrote[i].get(s, float('-inf')))
            out[ids[i]] = dict(ranked=order[:a.keep], written=len(order),
                               pool=dict(smiles=order, write=[round(wrote[i].get(s, float('nan')), 3) for s in order], views=[by_view[i].get(s, {}) for s in order], firsts=firsts[i]))
    for i in ([] if a.write_only else wanted):
        spectra = corpus.spectra_of(i)
        texts = list(written[i].items())
        every = [sl.measured_mass(float(corpus.spec['precursor_mz'][s]), vocabulary['adducts'][int(corpus.spec['adduct'][s])]) for s in spectra] if (a.mass_ppm or pooled) and texts else []
        fits = mass_fits(texts, every, a.mass_ppm)               # the mass gate: a structure whose mass fits no measured mass goes behind those that fit (a mislabelled adduct keeps it); nothing fits: the list as written
        impossible += 0 if fits is None else int((~fits).sum())
        make = lambda smiles, text, s: (lambda m: layout(m, 3) if layout is not None else m)(row(asked.get(i, {}).get(smiles, text), s, spell_marker))
        score_own = np.asarray([s in own_smiles[i] for s, _ in texts], bool) if getattr(a, 'score_batches', 'mixed') == 'isolated' else None
        total, told, length, scored = structure_sums(texts, spectra, make, lambda rows: score_rows(rows, 256, [r[1] for r in rows]), own=score_own)   # one spectrum's prompt: every candidate's row under it shares it
        clock['rows'] += scored
        order = mass_first(structure_order(total, told), fits)[:a.keep]
        out[ids[i]] = dict(ranked=[texts[k][0] for k in order], scores=[round(float(total[k]), 3) for k in order], written=len(texts), **({'heads': heads[i]} if i in heads else {}))
        forward, seen, peaks = np.zeros(len(texts)), np.zeros(len(texts), int), np.zeros(len(texts), int)
        if shared and (len(texts) > 1 or a.anchor == 'pool'):                            # the same weights score the spectrum under each written structure
            rows, owner = [], []
            for k, (smiles, text) in enumerate(texts):
                mass = sl.neutral_mass_of(text)
                for s in spectra:
                    lo, hi = corpus.peak_offsets[s], corpus.peak_offsets[s + 1]
                    made = sl.encode2(text, mass, float(corpus.spec['precursor_mz'][s]), int(corpus.spec['adduct'][s]), int(corpus.spec['instrument'][s]), float(corpus.spec['ce'][s]),
                                      corpus.mz[lo:hi], corpus.intensity[lo:hi], max_peaks=max_peaks, floor=floor, fine=fine, notes=notes,
                                      peaks=spectrum_peaks(s, 1, corpus.mz[lo:hi], corpus.intensity[lo:hi]))
                    if layout is not None:
                        made = layout(made, 2)
                    if made is not None:
                        rows.append(made); owner.append(k); peaks[k] += len(made[0]) - made[1]
            if rows:
                score_forward = lambda part: score_rows(part, 128, [r[1] - (sl.PREFIX2 - 3) for r in part])
                np.add.at(forward, np.asarray(owner), score_forward(rows) if score_own is None else score_partitioned(rows, owner, score_own, score_forward))   # BOS <structure> SEP <mass>: one candidate's rows share it
                np.add.at(seen, np.asarray(owner), 1)
                clock['rows'] += len(rows)
            whole = scored_everywhere(told, seen)                # a structure some spectrum could not be scored under, in either direction, goes last
            if a.anchor != 'off':
                own_mask = np.asarray([s in own_smiles[i] for s, _ in texts], bool) if a.anchor == 'own' else np.ones(len(texts), bool)
                try:
                    both = anchor_scores(exported_scores(total), exported_scores(forward), seen, own_mask, a.z_weight, mode=a.anchor)
                except ValueError as exc:
                    raise ValueError(f'{ids[i]}: {exc}') from exc
                off = [min((abs(sl.neutral_mass_of(text) - x) / x * 1e6 for x in every if x), default=None) if a.anchor == 'off' or sl.neutral_mass_of(text) is not None else None for _, text in texts]
                order = mass_first(np.argsort(-both, kind='stable'), exported_mass_fits(off, a.mass_ppm))[:a.keep]
                out[ids[i]].update(ranked_both=[texts[k][0] for k in order], forward=[round(float(forward[k]), 3) for k in order])
            elif rows and whole.sum() > 1:
                if a.fuse == 'fixed':                            # a scale that does not depend on what else is in the list
                    both = np.where(whole, fixed_score(total, told * length, forward, peaks, a.fuse_weight), -np.inf)
                else:
                    both = z_fused(total, forward, whole, a.z_weight)
                order = mass_first(np.argsort(-both, kind='stable'), fits)[:a.keep]
                out[ids[i]].update(ranked_both=[texts[k][0] for k in order], forward=[round(float(forward[k]), 3) for k in order])
        if pooled:                                               # everything in the pool, raw: any fusion can be recomputed from it
            off = [min((abs(sl.neutral_mass_of(text) - x) / x * 1e6 for x in every if x), default=None) if a.anchor == 'off' or sl.neutral_mass_of(text) is not None else None for _, text in texts]
            out[ids[i]]['pool'] = dict(smiles=[s for s, _ in texts], total=[round(float(x), 3) for x in total], rows=told.tolist(), structure_tokens=length.tolist(),
                                       forward=[round(float(x), 3) for x in forward], forward_rows=seen.tolist(), peak_tokens=peaks.tolist(),
                                       ppm=[None if x is None else round(float(x), 2) for x in off], views=[by_view[i].get(s, {}) for s, _ in texts], firsts=firsts[i])
    clock['scoring'] = time.time() - began
    for i, texts in raws.items():                                # the forced openings' raw completions, best first
        if ids[i] in out:
            out[ids[i]]['forced'] = [list(x) for x in sorted(texts, reverse=True)[:8]]
    if a.force_open and a.open_place:
        for i, at in true_place.items():
            if ids[i] in out:
                out[ids[i]]['opening_place'] = at
    if a.value_data:                                             # completion-value training rows: (molecule, step, parent state, token, label)
        mol_of = {np.asarray(prefix).tobytes(): i for i, prefix, _ in plain_work}
        rows = [(mol_of.get(k, -1), *r) for k, rec in record_of.items() for r in rec.get('rows', [])]
        np.savez(a.value_data, molecule=np.asarray([ids[m] if m >= 0 else '' for m, *_ in rows]), step=np.asarray([r[1] for r in rows], np.int16),
                 state=np.stack([r[2] for r in rows]) if rows else np.zeros((0, 0), np.float16), token=np.asarray([r[3] for r in rows], np.int32),
                 label=np.asarray([r[4] for r in rows], np.int8))
    if a.trace:                                                  # evaluation only: where the beam lost the true structure's text
        for i, prefix, _ in plain_work:
            f = follow_of.get(np.asarray(prefix).tobytes())
            if ids[i] not in out:
                continue
            entry = dict(view=view_of.get((i, np.asarray(prefix).tobytes()), 'own'), writable=f is not None)
            if f is not None:
                entry.update(text=f['text'], tokens=len(f['tokens']), fate=f.get('fate'), at=f.get('at'),
                             **{k: f[k] for k in ('rank', 'margin', 'score', 'returned') if k in f}, steps=f.get('steps', []),
                             **(dict(ahead=[None if x is None else sl.text_of(x) for x in f['ahead']], descendants=[(b, v, sl.text_of(x)) for b, v, x in f['descendants']]) if 'ahead' in f else {}))
                if a.trace_prompt and f.get('fate') == 'pruned' and 'ahead' in f:
                    entry.update(prompt=[int(t) for t in np.asarray(prefix)], true_tokens=[int(t) for t in f['tokens']],
                                 ahead_tokens=[None if x is None else [int(t) for t in x] for x in f['ahead']])
            out[ids[i]].setdefault('trace', []).append(entry)
    if a.probe:                                                  # evaluation only: what the search would have summed for the true structure
        import csv
        from casmi import supply_probe
        truth = {r['molecule_id']: r['smiles'] for r in csv.DictReader(open(a.probe))}
        numbers = form.endswith((':masses', ':formula'))
        rows, where = [], []
        for i, prefix, _ in plain_work:
            mol = Chem.MolFromSmiles(truth.get(ids[i], '') or '')
            own = sl.structure_text(Chem.MolToSmiles(mol, isomericSmiles=False), form) if mol is not None else None
            tail = None
            for s in corpus.spectra_of(i) if own else []:
                made = row(own, s)
                if made is not None:
                    tail = np.asarray(made[0][made[1]:]); break
            if tail is None:                                     # the true structure cannot be written in this row form
                out[ids[i]].setdefault('probe', []).append(dict(view=view_of.get((i, np.asarray(prefix).tobytes()), 'own'), writable=False))
                continue
            read = np.asarray(on_grid([prefix])[0], np.asarray(prefix).dtype)       # the prefix as the search wrote from it (S294)
            rows.append((np.concatenate([read, tail.astype(read.dtype)]), len(read))); where.append((i, prefix, own, tail))
        spelled = {}                                             # index into `where` -> [(summed score, spelling)] of other spellings of the true structure
        if a.probe_spellings:
            more, owner = [], []
            for w, (i, prefix, own, tail) in enumerate(where):
                head, _, canonical = own.rpartition('|')
                mol = Chem.MolFromSmiles(canonical)
                for s in dict.fromkeys(Chem.MolToRandomSmilesVect(mol, a.probe_spellings, randomSeed=w + 1, isomericSmiles=False)):
                    made = next((m for m in (row((head + '|' if head else '') + s, sp) for sp in corpus.spectra_of(i)) if m is not None), None) if s != canonical else None
                    if made is not None:
                        read = np.asarray(on_grid([prefix])[0], np.asarray(prefix).dtype)
                        more.append((np.concatenate([read, np.asarray(made[0][made[1]:]).astype(read.dtype)]), len(read))); owner.append((w, s))
            for (w, s), (logp, _, _) in zip(owner, supply_probe.token_scores(model, more, numbers=numbers, device=a.device, batch=64)):
                spelled.setdefault(w, []).append((round(float(logp.sum()), 3), s))
        for w, ((i, prefix, own, tail), (logp, preferred, rank)) in enumerate(zip(where, supply_probe.token_scores(model, rows, numbers=numbers, device=a.device))):
            key = (i, np.asarray(prefix).tobytes())
            kept = finished.get(key, [])
            bar = next((k for k, x in enumerate(tail) if supply_probe.spell(x) == '|'), None)
            away = supply_probe.first_departure(logp, preferred, rank, tail)
            out[ids[i]].setdefault('probe', []).append(dict(
                view=view_of.get(key, 'own'), writable=True, text=own, answer=round(float(logp.sum()), 3), tokens=len(tail), bar=bar,
                lost=supply_probe.where_lost(float(logp.sum()), kept), finished=kept,
                token_logp=[round(float(x), 2) for x in logp], rank=[int(x) for x in rank],
                first_departure=None if away is None else dict(at=away[0], wanted=away[1], preferred=away[2], logp=round(away[3], 2)),
                **(dict(spellings=dict(scores=sorted((x for x, _ in spelled.get(w, [])), reverse=True), best=max(spelled.get(w, [(None, None)]))[1])) if a.probe_spellings else {})))
    summary = dict(molecules=len(out), prefixes=clock['prefixes'], beams=a.beams, structure=form, precursor_only=a.precursor_only, mz_grid=grid_spec if grid else None, **counts, mean_distinct_structures=round(float(np.mean([v['written'] for v in out.values()])), 2),
                   **(dict(heads=a.heads, ppm=a.ppm, mean_formulas_enumerated=round(float(np.mean(enumerated)), 1), molecules_without_formula=int(sum(n == 0 for n in enumerated))) if a.heads else {}),
                   **(dict(mass_ppm=a.mass_ppm, mass_gate='misfits behind', structures_moved_behind_for_mass=impossible) if a.mass_ppm else {}),
                   **(dict(sketch=True) if a.sketch else {}), **(dict(spelling=a.spelling, marker=spell_marker) if a.spelling else {}),
                   **(dict(offsets=True, prefixes_with_offsets=offsets_used[1], prefixes_too_long_for_offsets=offsets_used[0]) if a.offsets else {}),
                   **(dict(joint=a.joint, joint_order=a.joint_order, molecules_written_jointly=len(joint_used), mean_acquisitions_in_a_joint_prefix=round(float(np.mean(joint_used)), 2) if joint_used else 0.) if a.joint else {}),
                   **(dict(joint_room=a.joint_room, joint_prefixes_beyond_old_room=joint_counts['beyond_old_room'], joint_fell_back=joint_counts['fell_back']) if a.joint and not a.joint_all else {}),
                   texts_cut_at_context=joint_counts['cut_without_fallback'],
                   **(dict(joint_all='compact' if a.joint_compact else 'full', context=int(state['config']['context']),
                           **(dict(compact_context=a.joint_compact_context) if a.joint_compact else {}), all_spectra=all_counts) if a.joint_all else {}),
                   **(dict(views=views, trigger=a.trigger, molecules_read_further=triggered, mean_prefixes=round(clock['prefixes'] / max(len(out), 1), 2),
                           by_view={k: dict(prefixes=n, seconds=round(s, 1)) for k, (n, s) in by_kind.items()}) if views else {}),
                   **(dict(by_view={k: dict(prefixes=n, seconds=round(s, 1)) for k, (n, s) in by_kind.items()}) if pooled and not views else {}),
                   **(dict(extra=[str(x) for x in a.extra]) if a.extra else {}),
                   **(dict(anchor=a.anchor) if a.anchor != 'off' else {}), **(dict(dedup=a.dedup) if a.dedup != 'off' else {}),
                   **(dict(score_batches=a.score_batches) if a.score_batches != 'mixed' else {}),
                   **(dict(fuse=a.fuse, fuse_weight=a.fuse_weight) if a.fuse != 'z' else {}), **(dict(z_weight=a.z_weight) if a.z_weight != 1 else {}),
                   **(dict(traced=sum(1 for v in out.values() for _ in v.get('trace', []))) if a.trace else {}), **(dict(gate=True) if a.gate else {}),
                   **(dict(lookahead={k: v for k, v in lookahead.items() if not k.startswith('_')}) if lookahead else {}),
                   **(dict(value_head=a.value_head, value_lambda=a.value_lambda, value_extra=a.value_extra, value_shuffle=a.value_shuffle) if a.value_head else {}),
                   **(dict(value_rows=sum(len(r.get('rows', [])) for r in record_of.values())) if a.value_data else {}),
                   **(dict(mix=dict(beams=a.mix_beams, lanes=a.mix_lanes, lane_width=a.mix_lane_width, depth=a.mix_depth, samples=a.mix_samples, temperature=a.mix_temperature, placebo=a.mix_placebo)) if a.mix else {}),
                   **(dict(part=a.part) if a.part else {}),
                   **(dict(layout='declared', rows_not_fitting=missed) if layout is not None else {}),
                   **(dict(write_only=True) if a.write_only else {}), **(dict(self_budget=True) if a.self_budget else {}), **(dict(prior=True) if a.prior else {}), **(dict(budget='atoms, branches and rings closed') if a.budget or a.self_budget else {}), **(dict(force_open=a.force_open, force_depth=a.force_depth) if a.force_open else {}), **(dict(open_depth=a.open_depth, open_count=a.open_count, head_beams=a.head_beams) if a.open_depth else {}), **(dict(probe=a.probe) if a.probe else {}), **(dict(samples=a.samples, temperature=a.temperature, top_p=a.top_p) if a.samples else {}),
                   seconds_writing=round(clock['writing'], 1), seconds_scoring=round(clock['scoring'], 1), rows_scored=clock['rows'], seconds=round(time.time() - started))
    Path(a.out).write_text(json.dumps(dict(summary=summary, molecules=out)))
    if lookahead is not None and a.lookahead_stats:
        Path(a.lookahead_stats).write_text(json.dumps(lookahead['_stats']))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
