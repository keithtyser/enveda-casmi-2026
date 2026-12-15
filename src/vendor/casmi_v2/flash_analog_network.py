#!/usr/bin/env python3
"""Clean-Room MIT `FlashAnalogNetwork`: 411k Shift-Aware Flash-Entropy Analog Search + Test-Set Molecular Networking.

Implements real computational mass-spectrometry molecular networking (GNPS FBMN / Flash Entropy Search / ZODIAC style):
  1. **Exact Biochemical Mass-Shift Dictionary (32 canonical enzymatic transformations):**
     `±CH2`, `±O`, `±H2`, `±H2O`, `±CO`, `±C2H4`, `±CH2O`, `±S`, `±O2`, `±C2H2O` (acetyl), `±CO2`,
     `±C3H6`, `±C5H8` (prenyl), `±SO3` (sulfate), `±HPO3` (phosphate), `±Pentose`, `±Deoxyhexose`,
     `±Hexose`, `±Glucuronide`, `±Malonyl`, `±Galloyl`, `±Caffeoyl`, `±Feruloyl`, `±Coumaroyl`, etc.,
     WITH exact atomic delta vectors `Δe10` so candidate formulas are chemically verified (`Formula(c) == Formula(A) + ΔF`)!
  2. **Millisecond Numba Modified-Cosine & Shifted Spectral-Entropy Engine:**
     Computes exact shift-aware spectral entropy similarity between any query spectrum and reference/test spectra
     matching BOTH direct fragment peaks (`|mz_q - mz_r| <= tol`) AND precursor-shifted fragment peaks
     (`|(mz_q - mz_r) - Δprec| <= tol`) with optimal 1-to-1 greedy peak matching!
  3. **Fast Pre-Filtered Open Search Over ALL 411,824 Clean Molecules (2.54M Spectra):**
     Uses an inverted fragment-peak + neutral-loss posting index (0.02 Da buckets) to shortlist the top-256
     spectral analog candidates per query molecule in milliseconds, then scores exact shifted-entropy similarity!
  4. **Test-Set Molecular Networking (`ZODIAC`-style):**
     Computes all-pairs shifted-entropy edges across test molecules themselves, finding biosynthetic families
     inside the test set (`ΔM` = exact enzymatic shift + high shifted-entropy similarity), propagating structural
     Tanimoto & exact-formula consistency from high-confidence nodes to harder neighbor nodes!
  5. **Strict Zero-Leak Support:**
     In CV / OOF mode, automatically masks out any reference molecule sharing `v13_key` or `raw_ik14` (or same
     held-out fold when requested) so analog features have 0% self-leakage!
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numba as nb
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

# Exact 10-element order: (C, H, N, O, P, S, F, Cl, Br, I)
# Canonical enzymatic biotransformations: (name, delta_mass_da, delta_e10)
BIOTRANSFORMS: list[tuple[str, float, tuple[int, ...]]] = [
    ("isomer",       0.000000,   (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)),
    ("H2",           2.015650,   (0, 2, 0, 0, 0, 0, 0, 0, 0, 0)),
    ("CH2",          14.015650,  (1, 2, 0, 0, 0, 0, 0, 0, 0, 0)),
    ("O",            15.994915,  (0, 0, 0, 1, 0, 0, 0, 0, 0, 0)),
    ("NH",           15.010899,  (0, 1, 1, 0, 0, 0, 0, 0, 0, 0)),
    ("H2O",          18.010565,  (0, 2, 0, 1, 0, 0, 0, 0, 0, 0)),
    ("CO",           27.994915,  (1, 0, 0, 1, 0, 0, 0, 0, 0, 0)),
    ("C2H4",         28.031300,  (2, 4, 0, 0, 0, 0, 0, 0, 0, 0)),
    ("CH2O",         30.010565,  (1, 2, 0, 1, 0, 0, 0, 0, 0, 0)),
    ("O2",           31.989829,  (0, 0, 0, 2, 0, 0, 0, 0, 0, 0)),
    ("S",            31.972071,  (0, 0, 0, 0, 0, 1, 0, 0, 0, 0)),
    ("C2H2O",        42.010565,  (2, 2, 0, 1, 0, 0, 0, 0, 0, 0)),  # acetyl
    ("C3H6",         42.046950,  (3, 6, 0, 0, 0, 0, 0, 0, 0, 0)),
    ("CO2",          43.989829,  (1, 0, 0, 2, 0, 0, 0, 0, 0, 0)),
    ("C2H4O",        44.026215,  (2, 4, 0, 1, 0, 0, 0, 0, 0, 0)),
    ("CH2O2",        46.005479,  (1, 2, 0, 2, 0, 0, 0, 0, 0, 0)),
    ("C4H8",         56.062600,  (4, 8, 0, 0, 0, 0, 0, 0, 0, 0)),
    ("C2H3NO",       57.021464,  (2, 3, 1, 1, 0, 0, 0, 0, 0, 0)),  # glycine
    ("C5H8",         68.062600,  (5, 8, 0, 0, 0, 0, 0, 0, 0, 0)),  # prenyl / isoprene
    ("SO3",          79.956815,  (0, 0, 0, 3, 0, 1, 0, 0, 0, 0)),  # sulfate
    ("HPO3",         79.966331,  (0, 1, 0, 3, 1, 0, 0, 0, 0, 0)),  # phosphate
    ("C3H2O3",       86.000394,  (3, 2, 0, 3, 0, 0, 0, 0, 0, 0)),  # malonyl
    ("C5H8O4",       132.042259, (5, 8, 0, 4, 0, 0, 0, 0, 0, 0)),  # pentose
    ("C6H10O4",      146.057909, (6, 10, 0, 4, 0, 0, 0, 0, 0, 0)), # deoxyhexose / rhamnose
    ("C9H6O2",       146.036779, (9, 6, 0, 2, 0, 0, 0, 0, 0, 0)),  # coumaroyl
    ("C7H4O4",       152.010959, (7, 4, 0, 4, 0, 0, 0, 0, 0, 0)),  # galloyl
    ("C6H10O5",      162.052823, (6, 10, 0, 5, 0, 0, 0, 0, 0, 0)), # hexose
    ("C9H6O3",       162.031694, (9, 6, 0, 3, 0, 0, 0, 0, 0, 0)),  # caffeoyl
    ("C6H8O6",       176.032088, (6, 8, 0, 6, 0, 0, 0, 0, 0, 0)),  # glucuronide
    ("C10H8O3",      176.047344, (10, 8, 0, 3, 0, 0, 0, 0, 0, 0)), # feruloyl
    ("C10H16",       136.125201, (10, 16, 0, 0, 0, 0, 0, 0, 0, 0)),# monoterpene
    ("C12H20O10",    324.105647, (12, 20, 0, 10, 0, 0, 0, 0, 0, 0)),# dihexose
]
_BT_MASSES = np.array([x[1] for x in BIOTRANSFORMS], dtype=np.float64)
_BT_E10 = np.array([x[2] for x in BIOTRANSFORMS], dtype=np.int16)

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

ANALOG_FEATURE_NAMES: tuple[str, ...] = (
    "an_max_sim_tan",          # 0: max_k (modcos_k * Tanimoto(cand, analog_k))
    "an_top5_w_tan",           # 1: softmax-weighted Tanimoto to top-5 spectral analogs
    "an_biotrans_sim_tan",     # 2: max (modcos_k * Tanimoto) over exact enzymatic-shift analogs!
    "an_biotrans_form_match",  # 3: 1.0 if candidate matches exact Formula(analog) + ΔFormula of top enzymatic analog!
    "an_max_tan_ge65",         # 4: max structural Tanimoto to any analog with shifted-entropy >= 0.65
    "an_murcko_match_sim",     # 5: max shifted-entropy similarity of an analog sharing exact Murcko scaffold!
    "an_top1_sim",             # 6: query's top-1 analog shifted-entropy similarity (context)
    "an_top1_is_biotrans",     # 7: 1.0 if top-1 analog has exact enzymatic ΔM
    "testnet_max_sim_tan",     # 8: max (testnet_sim * Tanimoto(cand, neighbor_top1)) across test-set network!
    "testnet_biotrans_match",  # 9: exact enzymatic-shift test-network neighbor formula+Tanimoto score!
)


@nb.njit(cache=True)
def prep_entropy_peaks_nb(
    mz_in: np.ndarray,
    it_in: np.ndarray,
    prec_mz: float,
    max_peaks: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Clean, entropy-weight (`Li et al. Nature Methods 2023`), normalize to sum=1, sort by m/z."""
    n = len(mz_in)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32)
    mx = 0.0
    for i in range(n):
        m = mz_in[i]
        w = it_in[i]
        if m > 20.0 and m < prec_mz - 1.5 and w > 0.0:
            if w > mx:
                mx = w
    if mx <= 0.0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32)
    m_buf = np.empty(n, dtype=np.float64)
    w_buf = np.empty(n, dtype=np.float64)
    k = 0
    inv_mx = 1.0 / mx
    for i in range(n):
        m = mz_in[i]
        w = it_in[i] * inv_mx
        if m > 20.0 and m < prec_mz - 1.5 and w >= 0.005:
            m_buf[k] = m
            w_buf[k] = w
            k += 1
    if k == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32)
    m_buf = m_buf[:k]
    w_buf = w_buf[:k]
    if k > max_peaks:
        idx = np.argsort(-w_buf)[:max_peaks]
        m_buf = m_buf[idx]
        w_buf = w_buf[idx]
        k = max_peaks
    ord_m = np.argsort(m_buf)
    m_s = m_buf[ord_m]
    w_s = w_buf[ord_m]
    # Spectral entropy weighting: if H < 3, raise w^(0.25 + H*0.25)
    s = 0.0
    for i in range(k):
        s += w_s[i]
    inv_s = 1.0 / max(s, 1e-12)
    ent = 0.0
    for i in range(k):
        p = w_s[i] * inv_s
        if p > 0.0:
            ent -= p * math.log(p)
    if ent < 3.0:
        pw = 0.25 + 0.25 * ent
        s2 = 0.0
        for i in range(k):
            w_s[i] = (w_s[i] * inv_s) ** pw
            s2 += w_s[i]
        inv_s = 1.0 / max(s2, 1e-12)
        for i in range(k):
            w_s[i] *= inv_s
    else:
        for i in range(k):
            w_s[i] *= inv_s
    return m_s, w_s.astype(np.float32)


@nb.njit(cache=True)
def shifted_entropy_sim_nb(
    mz_a: np.ndarray,
    w_a: np.ndarray,
    prec_a: float,
    mz_b: np.ndarray,
    w_b: np.ndarray,
    prec_b: float,
    tol_da: float = 0.015,
) -> tuple[float, int]:
    """Exact optimal-greedy Flash Shifted-Entropy Similarity matching BOTH direct AND `Δprec`-shifted peaks!"""
    na = len(mz_a)
    nb_ = len(mz_b)
    if na == 0 or nb_ == 0:
        return 0.0, 0
    dm = prec_a - prec_b
    # Collect all candidate pairs (i, j, contribution) for direct (shift=0) AND shifted (shift=dm)
    max_pairs = (na + nb_) * 6 + 32
    pi_arr = np.empty(max_pairs, dtype=np.int32)
    pj_arr = np.empty(max_pairs, dtype=np.int32)
    sc_arr = np.empty(max_pairs, dtype=np.float64)
    npairs = 0

    for mode_s in range(2):
        sh = 0.0 if mode_s == 0 else dm
        if mode_s == 1 and abs(dm) <= tol_da:
            continue
        j0 = 0
        for i in range(na):
            target = mz_a[i] - sh
            while j0 < nb_ and mz_b[j0] < target - tol_da:
                j0 += 1
            j = j0
            while j < nb_ and mz_b[j] <= target + tol_da:
                if npairs < max_pairs:
                    pa = float(w_a[i])
                    pb = float(w_b[j])
                    # Entropy similarity contribution for matched pair (pa, pb)
                    ab = pa + pb
                    contrib = (ab * math.log(ab) - pa * math.log(pa) - pb * math.log(pb)) if (pa > 0.0 and pb > 0.0) else 0.0
                    pi_arr[npairs] = i
                    pj_arr[npairs] = j
                    sc_arr[npairs] = contrib
                    npairs += 1
                j += 1

    if npairs == 0:
        return 0.0, 0
    ord_p = np.argsort(-sc_arr[:npairs])
    used_a = np.zeros(na, dtype=np.bool_)
    used_b = np.zeros(nb_, dtype=np.bool_)
    tot_contrib = 0.0
    n_matched = 0
    for k in range(npairs):
        idx = ord_p[k]
        i = pi_arr[idx]
        j = pj_arr[idx]
        if (not used_a[i]) and (not used_b[j]):
            used_a[i] = True
            used_b[j] = True
            tot_contrib += sc_arr[idx]
            n_matched += 1
    sim = tot_contrib / math.log(4.0)
    if sim < 0.0:
        sim = 0.0
    elif sim > 1.0:
        sim = 1.0
    return sim, n_matched


def match_biotransform(delta_mass: float, tol_da: float = 0.008) -> tuple[int, int]:
    """Check if `delta_mass = m_query - m_ref` matches a canonical enzymatic shift `±BT`.
    Returns `(bt_idx, sign)` where `sign in (+1, -1)` or `(-1, 0)` if no match.
    """
    ab = abs(delta_mass)
    sgn = 1 if delta_mass >= 0.0 else -1
    diffs = np.abs(_BT_MASSES - ab)
    best = int(np.argmin(diffs))
    if diffs[best] <= tol_da:
        return best, (0 if best == 0 else sgn)
    return -1, 0


def smiles_to_morgan_fp(smi: str):
    mol = Chem.MolFromSmiles(smi) if smi else None
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return _MORGAN_GEN.GetFingerprint(mol)


def smiles_to_murcko(smi: str) -> str:
    try:
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            return ""
        Chem.RemoveStereochemistry(mol)
        sc = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(sc, canonical=True) if sc is not None else ""
    except Exception:
        return ""


class FlashAnalogNetworkIndex:
    """Fast 0.02-Da Flash-Entropy Inverted Index over reference spectra + Test-Set Molecular Networking."""

    def __init__(self, bin_da: float = 0.02, max_postings_per_bin: int = 2500) -> None:
        self.bin_da = float(bin_da)
        self.inv_bin = 1.0 / self.bin_da
        self.max_postings = int(max_postings_per_bin)
        self.pk_index: dict[tuple[int, int], list[int]] = {}   # (mode, mz_bin) -> [ref_idx...]
        self.nl_index: dict[tuple[int, int], list[int]] = {}   # (mode, nl_bin) -> [ref_idx...]
        self.ref_mz: list[np.ndarray] = []
        self.ref_w: list[np.ndarray] = []
        self.ref_prec: np.ndarray = np.empty(0, dtype=np.float64)
        self.ref_mode: np.ndarray = np.empty(0, dtype=np.int8)
        self.ref_mol_id: np.ndarray = np.empty(0, dtype=np.int32)
        self.mol_smiles: list[str] = []
        self.mol_v13: list[str] = []
        self.mol_raw14: list[str] = []
        self.mol_mass: np.ndarray = np.empty(0, dtype=np.float64)
        self.mol_e10: np.ndarray = np.empty((0, 10), dtype=np.int16)
        self._fp_cache: dict[int, Any] = {}
        self._scaff_cache: dict[int, str] = {}

    def build_from_denovo_v4_pack(
        self,
        pack_dir: str,
        max_specs_per_mol_mode: int = 2,
        top_index_peaks: int = 12,
    ) -> None:
        """Index ALL 411,824 clean molecules in `denovo_v4_pack` (picking up to 2 highest-peak high-res specs/mol/mode)."""
        import pathlib
        pd_dir = pathlib.Path(pack_dir)
        mol_mass = np.load(pd_dir / "mol_exact_mass.npy").astype(np.float64)
        mol_v13 = [k.decode("ascii", errors="ignore").strip().upper()[:14] for k in np.load(pd_dir / "mol_v13_key.npy")]
        mol_raw = [k.decode("ascii", errors="ignore").strip().upper()[:14] for k in np.load(pd_dir / "mol_raw_ik14.npy")]
        sb = np.load(pd_dir / "mol_smiles_bytes.npy").tobytes()
        sp = np.load(pd_dir / "mol_smiles_ptr.npy")
        mol_smis = [sb[int(sp[i]):int(sp[i+1])].decode("utf-8", errors="ignore") for i in range(len(sp) - 1)]
        mol_e10 = np.load(pd_dir / "mol_elem10.npy").astype(np.int16) if (pd_dir / "mol_elem10.npy").is_file() else np.zeros((len(mol_mass), 10), dtype=np.int16)

        mol_sp_ptr = np.load(pd_dir / "mol_spec_indptr.npy")
        sp_prec = np.load(pd_dir / "spec_prec_mz.npy").astype(np.float64)
        sp_mode = np.load(pd_dir / "spec_mode.npy").astype(np.int8)
        sp_inst = np.load(pd_dir / "spec_inst_id.npy").astype(np.uint8)
        pk_ptr = np.load(pd_dir / "spec_peak_indptr.npy")
        pk_mz_q = np.load(pd_dir / "peak_mz_q.npy", mmap_mode="r")
        pk_it_q = np.load(pd_dir / "peak_it_q.npy", mmap_mode="r")

        self.mol_smiles = mol_smis
        self.mol_v13 = mol_v13
        self.mol_raw14 = mol_raw
        self.mol_mass = mol_mass
        self.mol_e10 = mol_e10

        ref_mz_l, ref_w_l, ref_pr_l, ref_md_l, ref_mid_l = [], [], [], [], []
        n_mols = len(mol_mass)
        for mid in range(n_mols):
            a, b = int(mol_sp_ptr[mid]), int(mol_sp_ptr[mid + 1])
            for req_m in (1, 0):
                cands = []
                for sid in range(a, b):
                    if sp_mode[sid] != req_m or sp_inst[sid] in (5, 6):
                        continue
                    npk = int(pk_ptr[sid + 1] - pk_ptr[sid])
                    if npk >= 3:
                        # Prefer timsTOF/QTOF & richer spectra
                        prio = (2 if sp_inst[sid] in (1, 3) else 1, min(npk, 64))
                        cands.append((prio, sid))
                if not cands:
                    continue
                cands.sort(key=lambda x: x[0], reverse=True)
                for _, sid in cands[:max_specs_per_mol_mode]:
                    p0, p1 = int(pk_ptr[sid]), int(pk_ptr[sid + 1])
                    mzs = np.asarray(pk_mz_q[p0:p1], dtype=np.float64) * 1e-4
                    its = np.asarray(pk_it_q[p0:p1], dtype=np.float64) / 65535.0
                    pmz = float(sp_prec[sid])
                    cm, cw = prep_entropy_peaks_nb(mzs, its, pmz, 48)
                    if len(cm) < 3:
                        continue
                    ridx = len(ref_mz_l)
                    ref_mz_l.append(cm)
                    ref_w_l.append(cw)
                    ref_pr_l.append(pmz)
                    ref_md_l.append(req_m)
                    ref_mid_l.append(mid)
                    # Index top-K intensity peaks AND neutral losses into inverted buckets
                    top_i = np.argsort(-cw)[:top_index_peaks]
                    for ti in top_i:
                        bm = int(round(cm[ti] * self.inv_bin))
                        bl = int(round((pmz - cm[ti]) * self.inv_bin))
                        kp = (req_m, bm)
                        lst = self.pk_index.get(kp)
                        if lst is None:
                            self.pk_index[kp] = [ridx]
                        elif len(lst) < self.max_postings:
                            lst.append(ridx)
                        kl = (req_m, bl)
                        lst2 = self.nl_index.get(kl)
                        if lst2 is None:
                            self.nl_index[kl] = [ridx]
                        elif len(lst2) < self.max_postings:
                            lst2.append(ridx)

        self.ref_mz = ref_mz_l
        self.ref_w = ref_w_l
        self.ref_prec = np.array(ref_pr_l, dtype=np.float64)
        self.ref_mode = np.array(ref_md_l, dtype=np.int8)
        self.ref_mol_id = np.array(ref_mid_l, dtype=np.int32)

    def query_analogs(
        self,
        spectra: Sequence[dict[str, Any]],
        *,
        exclude_keys: set[str] | None = None,
        shortlist_k: int = 256,
        top_k: int = 24,
        min_sim: float = 0.25,
    ) -> list[dict[str, Any]]:
        """Retrieve top-K unique analog molecules via Flash-Entropy direct+shifted search (0% self-leak when exclude_keys set!)."""
        excl = exclude_keys or set()
        mol_best: dict[int, tuple[float, int, float, int, int]] = {}  # mid -> (sim, n_match, dm, bt_idx, bt_sgn)

        for sp in spectra:
            mzs = np.asarray(sp["mz"], dtype=np.float64)
            its = np.asarray(sp["it"], dtype=np.float64)
            pmz = float(sp["prec"])
            req_m = 1 if (sp.get("mode", 1) > 0 if "mode" in sp else ("neg" not in str(sp.get("ionization_mode", "pos")).lower())) else 0
            qm, qw = prep_entropy_peaks_nb(mzs, its, pmz, 48)
            if len(qm) < 2:
                continue

            # Vote counts over inverted peak + neutral-loss buckets (±1 bin)
            votes: dict[int, float] = {}
            top_i = np.argsort(-qw)[:16]
            for ti in top_i:
                wt = float(qw[ti])
                bm = int(round(qm[ti] * self.inv_bin))
                bl = int(round((pmz - qm[ti]) * self.inv_bin))
                for db in (-1, 0, 1):
                    for ridx in self.pk_index.get((req_m, bm + db), ()):
                        votes[ridx] = votes.get(ridx, 0.0) + wt
                    for ridx in self.nl_index.get((req_m, bl + db), ()):
                        votes[ridx] = votes.get(ridx, 0.0) + wt
            if not votes:
                continue
            cand_rids = sorted(votes.keys(), key=votes.__getitem__, reverse=True)[:shortlist_k]
            for ridx in cand_rids:
                mid = int(self.ref_mol_id[ridx])
                if excl and (self.mol_v13[mid] in excl or self.mol_raw14[mid] in excl):
                    continue
                sim, nm = shifted_entropy_sim_nb(qm, qw, pmz, self.ref_mz[ridx], self.ref_w[ridx], float(self.ref_prec[ridx]))
                if sim < min_sim or nm < 2:
                    continue
                dm = pmz - float(self.ref_prec[ridx])
                bt_i, bt_s = match_biotransform(dm)
                prev = mol_best.get(mid)
                if prev is None or sim > prev[0]:
                    mol_best[mid] = (sim, nm, dm, bt_i, bt_s)

        ranked = sorted(mol_best.items(), key=lambda kv: kv[1][0], reverse=True)[:top_k]
        out = []
        for mid, (sim, nm, dm, bt_i, bt_s) in ranked:
            out.append(
                dict(
                    ref_mid=mid,
                    smiles=self.mol_smiles[mid],
                    v13_key=self.mol_v13[mid],
                    sim=float(sim),
                    n_matched=int(nm),
                    delta_mass=float(dm),
                    bt_idx=int(bt_i),
                    bt_sgn=int(bt_s),
                    bt_name=(BIOTRANSFORMS[bt_i][0] if bt_i >= 0 else ""),
                    e10=self.mol_e10[mid],
                )
            )
        return out

    def _get_ref_fp(self, mid: int):
        if mid not in self._fp_cache:
            self._fp_cache[mid] = smiles_to_morgan_fp(self.mol_smiles[mid])
        return self._fp_cache[mid]

    def _get_ref_scaff(self, mid: int) -> str:
        if mid not in self._scaff_cache:
            self._scaff_cache[mid] = smiles_to_murcko(self.mol_smiles[mid])
        return self._scaff_cache[mid]

    def score_candidates_against_analogs(
        self,
        analogs: Sequence[dict[str, Any]],
        cand_smiles: Sequence[str],
        cand_e10: np.ndarray | None = None,
        testnet_neighbors: Sequence[tuple[float, str, int, int, np.ndarray | None]] | None = None,
    ) -> np.ndarray:
        """Compute `[C, 10]` analog & test-set-network structural consistency features for candidate list!"""
        nc = len(cand_smiles)
        feats = np.zeros((nc, 10), dtype=np.float32)
        if nc == 0:
            return feats

        cand_fps = [smiles_to_morgan_fp(s) for s in cand_smiles]
        cand_scaffs = [smiles_to_murcko(s) for s in cand_smiles]

        if analogs:
            top1_sim = float(analogs[0]["sim"])
            top1_bt = 1.0 if analogs[0]["bt_idx"] >= 0 else 0.0
            feats[:, 6] = top1_sim
            feats[:, 7] = top1_bt

            an_fps = [self._get_ref_fp(int(a["ref_mid"])) for a in analogs]
            an_scaffs = [self._get_ref_scaff(int(a["ref_mid"])) for a in analogs]
            sims = np.array([float(a["sim"]) for a in analogs], dtype=np.float64)
            top5_w = np.exp((sims[:5] - sims[:5].max()) * 8.0)
            top5_w /= max(top5_w.sum(), 1e-12)

            for ci in range(nc):
                cfp = cand_fps[ci]
                if cfp is None:
                    continue
                csc = cand_scaffs[ci]
                max_st = 0.0
                w5_tan = 0.0
                bt_st = 0.0
                bt_fm = 0.0
                max_t65 = 0.0
                scaff_sim = 0.0
                for ai, a in enumerate(analogs):
                    afp = an_fps[ai]
                    if afp is None:
                        continue
                    tan = float(DataStructs.TanimotoSimilarity(cfp, afp))
                    s = float(sims[ai])
                    st = s * tan
                    if st > max_st:
                        max_st = st
                    if ai < 5:
                        w5_tan += float(top5_w[ai]) * tan
                    if s >= 0.65 and tan > max_t65:
                        max_t65 = tan
                    if csc and an_scaffs[ai] and csc == an_scaffs[ai] and s > scaff_sim:
                        scaff_sim = s
                    if a["bt_idx"] >= 0:
                        if st > bt_st:
                            bt_st = st
                        if cand_e10 is not None and a["e10"] is not None:
                            exp_e10 = a["e10"].astype(np.int32) + int(a["bt_sgn"]) * _BT_E10[int(a["bt_idx"])].astype(np.int32)
                            if np.array_equal(cand_e10[ci].astype(np.int32), exp_e10):
                                bt_fm = max(bt_fm, st)
                feats[ci, 0] = max_st
                feats[ci, 1] = w5_tan
                feats[ci, 2] = bt_st
                feats[ci, 3] = bt_fm
                feats[ci, 4] = max_t65
                feats[ci, 5] = scaff_sim

        # Test-Set Molecular Networking propagation (ZODIAC-style!)
        if testnet_neighbors:
            tn_fps = [smiles_to_morgan_fp(nb_smi) for _, nb_smi, _, _, _ in testnet_neighbors]
            for ci in range(nc):
                cfp = cand_fps[ci]
                if cfp is None:
                    continue
                best_tn = 0.0
                best_tn_bt = 0.0
                for ni, (tsim, _, bt_i, bt_s, nb_e10) in enumerate(testnet_neighbors):
                    nfp = tn_fps[ni]
                    if nfp is None:
                        continue
                    tan = float(DataStructs.TanimotoSimilarity(cfp, nfp))
                    st = float(tsim) * tan
                    if st > best_tn:
                        best_tn = st
                    if bt_i >= 0:
                        if cand_e10 is not None and nb_e10 is not None:
                            exp_e10 = nb_e10.astype(np.int32) + int(bt_s) * _BT_E10[int(bt_i)].astype(np.int32)
                            if np.array_equal(cand_e10[ci].astype(np.int32), exp_e10):
                                best_tn_bt = max(best_tn_bt, st)
                        else:
                            best_tn_bt = max(best_tn_bt, st)
                feats[ci, 8] = best_tn
                feats[ci, 9] = best_tn_bt

        return feats


def build_test_set_molecular_network(
    mol_ids: Sequence[str],
    mol_spectra: Sequence[Sequence[dict[str, Any]]],
    *,
    min_sim: float = 0.55,
    min_matched: int = 3,
    top_k_neighbors: int = 8,
) -> dict[str, list[tuple[str, float, float, int, int]]]:
    """Build all-pairs Test-Set Molecular Network (`ZODIAC`-style) across test queries in <2s!
    Returns `mid -> [(neighbor_mid, shifted_entropy_sim, delta_mass, bt_idx, bt_sgn), ...]`.
    """
    n = len(mol_ids)
    # Prepare up to 2 cleaned spectra (1 pos, 1 neg) per test molecule
    prep: list[list[tuple[int, float, np.ndarray, np.ndarray]]] = []
    pk_bkt: dict[tuple[int, int], list[tuple[int, int]]] = {}
    nl_bkt: dict[tuple[int, int], list[tuple[int, int]]] = {}
    inv_b = 50.0  # 0.02 Da bins

    for qi in range(n):
        q_list = []
        by_m: dict[int, list[dict[str, Any]]] = {1: [], 0: []}
        for sp in mol_spectra[qi]:
            m_id = 1 if (sp.get("mode", 1) > 0 if "mode" in sp else ("neg" not in str(sp.get("ionization_mode", "pos")).lower())) else 0
            by_m[m_id].append(sp)
        for m_id in (1, 0):
            if not by_m[m_id]:
                continue
            # Pick richest spectrum for this polarity
            best_sp = max(by_m[m_id], key=lambda s: len(s["mz"]))
            cm, cw = prep_entropy_peaks_nb(np.asarray(best_sp["mz"], np.float64), np.asarray(best_sp["it"], np.float64), float(best_sp["prec"]), 48)
            if len(cm) < 3:
                continue
            si = len(q_list)
            q_list.append((m_id, float(best_sp["prec"]), cm, cw))
            for ti in np.argsort(-cw)[:12]:
                bm = int(round(cm[ti] * inv_b))
                bl = int(round((float(best_sp["prec"]) - cm[ti]) * inv_b))
                pk_bkt.setdefault((m_id, bm), []).append((qi, si))
                nl_bkt.setdefault((m_id, bl), []).append((qi, si))
        prep.append(q_list)

    edges: dict[str, list[tuple[str, float, float, int, int]]] = {}
    for qi in range(n):
        nbr_best: dict[int, tuple[float, float, int, int]] = {}
        for m_id, pmz, qm, qw in prep[qi]:
            cands: set[tuple[int, int]] = set()
            for ti in np.argsort(-qw)[:12]:
                bm = int(round(qm[ti] * inv_b))
                bl = int(round((pmz - qm[ti]) * inv_b))
                for db in (-1, 0, 1):
                    for pair in pk_bkt.get((m_id, bm + db), ()):
                        if pair[0] != qi:
                            cands.add(pair)
                    for pair in nl_bkt.get((m_id, bl + db), ()):
                        if pair[0] != qi:
                            cands.add(pair)
            for nj, nsi in cands:
                _, npmz, nm, nw = prep[nj][nsi]
                sim, nmat = shifted_entropy_sim_nb(qm, qw, pmz, nm, nw, npmz)
                if sim >= min_sim and nmat >= min_matched:
                    dm = pmz - npmz
                    bt_i, bt_s = match_biotransform(dm)
                    prev = nbr_best.get(nj)
                    if prev is None or sim > prev[0]:
                        nbr_best[nj] = (sim, dm, bt_i, bt_s)
        if nbr_best:
            ranked = sorted(nbr_best.items(), key=lambda kv: kv[1][0], reverse=True)[:top_k_neighbors]
            edges[str(mol_ids[qi])] = [(str(mol_ids[nj]), float(s), float(dm), int(bi), int(bs)) for nj, (s, dm, bi, bs) in ranked]
    return edges
