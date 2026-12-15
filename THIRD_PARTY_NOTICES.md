# Third-Party Notices and Data Provenance

Team-authored code and adapters in this repository are licensed under the MIT License ([LICENSE](LICENSE)). Upstream libraries, pretrained checkpoints, and external chemical or spectral datasets keep their original licenses and terms. Preserve the notices below alongside any redistribution.

## Pretrained Backbones and Codebases

- **DreaMS** (Roman Bushuiev et al., *Nature Biotechnology* 2025; https://github.com/pluskal-lab/DreaMS, Zenodo `10997887`): Code under MIT License (`src/vendor/dz_code/CASMI-LICENSE-NOTICE.txt`); released self-supervised weights (`ssl_model.ckpt`) under CC BY 4.0. Permitted under host ruling `748882` (non-NIST self-supervised backbone).
- **MIST** (Samuel Goldman et al.; https://github.com/samgoldman97/mist): Code under MIT License (`src/vendor/mist/models/scaled/LICENSE`, Copyright (c) 2022 Samuel Goldman). MassSpecGym / MIST weights permitted by host ruling.
- **FIORA** (Nowatzky et al., *Nature Communications* 2025): Code under MIT License. Our `FIORA-v2` bond-cleavage weights are trained from scratch on allowed open spectra only.
- **RDKit 2026.03.3** (https://github.com/rdkit/rdkit, Kaggle wheel `metric/rdkit-2026-3-3-wheel`): BSD-3-Clause License. Official competition tautomer canonicalization dependency.
- **PyTorch, LightGBM, XGBoost, NumPy, SciPy, PyArrow, Pandas, scikit-learn, Numba, zstandard**: Upstream BSD, MIT, or Apache-2.0 licenses.

## Competition and Open Data Sources

- **Enveda CASMI 2026 Competition Data** (`train.parquet`, `test.parquet`): Host rulings (`745841`, `745072`) permit treating `train.parquet` as open source for training and derived artifacts while competition non-commercial terms protect test data. No competition data or hidden test SMILES are stored in Git.
- **GNPS and GNPS2 Direct Experimental Libraries** (`ALL_GNPS_NO_PROPOGATED` and open sub-libraries): CC0 / CC BY per source record. We strip AGPL-3.0 `BMDMS-NP` records (`227,307` rows) and putative matches (`19,111` rows). Host ruling (`745832`) permits `GNPS-NIST14-MATCHES`; no NIST20/23 or METLIN data is used.
- **MSnLib v8, MassBank, MoNA, MassSpecGym**: Per-record open licenses (CC0, CC BY, CC BY-SA, or CC BY-NC where noted; host ruling `748882` confirms NC labels alone do not exclude open-source-derived assets).
- **PubChem** (neutral mass, structure, and metadata tables): NIH Public Domain / open access.
- **LOTUS, COCONUT 2.0, LIPID MAPS LMSD, ChEBI, PubChemLite, NPAtlas**: Open structure databases accepted under host rulings (`745072`, `748882`, `750330`) under their respective CC0 / CC BY 4.0 / CC BY-NC 4.0 terms. Commercial AnalytiCon/MEGx-only rows (`1,170` rows) are excluded from the natural-product tier.

## Deterministic Cross-Validation Split Attribution

- `src/train/rebuild_identity_folds.py` reconstructs the 5-fold identity-disjoint validation partition (`277,566` structures, SHA-256 `54a1ea3cf4b7a4995138ee7481c7595fed32e050dee3e17d233487daa5cc1c5e`) directly from competition `train.parquet` using `RDKit 2026.03.3` and seed `20260930`.
- The fold-assignment convention follows the public fold-integer partition published by Kaggle participant `dmitriigluzdov` (`casmi26-identity-disjoint-validation-folds`; fold integers and training IDs only, with zero external spectra, labels, or weights used).
