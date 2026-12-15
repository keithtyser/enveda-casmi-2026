"""Pure-Physics `0.00 SD` FREEZE-Free `MAGMa_BDE_NL` & `MAGMa_D3` Fragment Scorer (`casmi26-v2`).

Zero learned weights, zero training data, zero memorization bias (`0.00 SD` FREEZE), and 100% deterministic.
Designed as a drop-in pure-physics fragment scorer for `Stage 5 v4` and live Kaggle CPU scoring (`<10 ms/mol`):

  1. `MAGMa_BDE_NL` (`magma_bde_nl_raw`, `magma_bde_nl_wf_z`):
     - Bond-Dissociation Energy (BDE) weighted combinatorial fragmentation up to depth `k <= 3`
       (`max_breaks = 3` for `n_bonds <= 38`, `2` for `<= 105`, `1` otherwise):
         * non-ring C-X: `0.7`, non-ring C-C: `1.0`
         * ring C-X: `1.1`, aliphatic ring C-C: `1.5`, double/aromatic bond: `2.5`
         * weight = `exp(-0.55 * min_cost) * (0.75 + 0.25 * exp(-2.0 * (err / tol)^2))`
     - Functional-group SMARTS-gated 0-cut neutral losses (`-H2O`, `-2H2O`, `-CO`, `-CO2`, `-NH3`,
       `-CH3OH`, `-HCOOH`, `-C2H2O`, `-Hexose`, `-Deoxyhexose`, `-Pentose`).
     - Polarity-aware H-shifts (`pos: -2..+3`, `neg: -3..+2`), all 11 positive/negative ion carriers,
       sqrt-normalized intensity weighting, and `tol = 5 mDa`.

  2. `MAGMa_D3` (`magma_d3_raw`, `magma_d3_wf_z`):
     - Minimum-cut-depth fragmentation (`k = 0..3`, weights `(1.0, 1.0, 0.6, 0.3)`), symmetric H-shifts
       (`-2..+3`), all positive/negative ion carriers, linear intensity weighting, and `tol = 5 mDa`.

Exact 0.000000 numerical parity with `exp2b_pure_physics.py` (`MAGMa_BDE_NL_polH` & `MAGMa_Depth3`),
with pre-sorted NL+BDE lookup tables, GIL-free Numba kernels, and thread-local RDKit SMARTS patterns.
"""
from __future__ import annotations

import math
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence

import numpy as np
from numba import njit
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# Exact monoisotopic atomic & ion carrier masses (matching `exp2b_pure_physics.py` bit-for-bit!)
AMU: dict[str, float] = {
    "C": 12.0,
    "H": 1.00782503207,
    "N": 14.0030740048,
    "O": 15.9949146196,
    "P": 30.97376163,
    "S": 31.97207100,
    "F": 18.99840322,
    "Cl": 34.96885268,
    "Br": 78.9183371,
    "I": 126.904473,
    "Na": 22.9897692809,
    "K": 38.96370668,
    "Si": 27.9769265325,
    "B": 11.0093054,
    "Se": 79.9165213,
}
H_M: float = AMU["H"]
E_M: float = 0.00054857990
PROTON: float = H_M - E_M
NH4_P: float = AMU["N"] + 4.0 * H_M - E_M
NA_P: float = AMU["Na"] - E_M
K_P: float = AMU["K"] - E_M
FORMATE_M: float = AMU["C"] + 2.0 * H_M + 2.0 * AMU["O"] - PROTON  # +44.998201
ACETATE_M: float = 2.0 * AMU["C"] + 4.0 * H_M + 2.0 * AMU["O"] - PROTON  # +59.013851
CL_M: float = AMU["Cl"] + E_M

CARRIERS: dict[str, tuple[float, ...]] = {
    "[M+H]+": (PROTON,),
    "[M]+": (0.0, PROTON),
    "[M-H2O+H]+": (PROTON,),
    "[M+H-H2O]+": (PROTON,),
    "[M-2H2O+H]+": (PROTON,),
    "[M+H-2H2O]+": (PROTON,),
    "[M+NH4]+": (PROTON, NH4_P),
    "[M+Na]+": (PROTON, NA_P),
    "[M+K]+": (PROTON, K_P),
    "[M-H]-": (-PROTON,),
    "[M-H2O-H]-": (-PROTON,),
    "[M-H-H2O]-": (-PROTON,),
    "[M-H-CO2]-": (-PROTON,),
    "[M+CH2O2-H]-": (-PROTON, FORMATE_M),
    "[M+FA-H]-": (-PROTON, FORMATE_M),
    "[M+HCOO]-": (-PROTON, FORMATE_M),
    "[M+CHO2]-": (-PROTON, FORMATE_M),
    "[M+C2H4O2-H]-": (-PROTON, ACETATE_M),
    "[M+CH3COO]-": (-PROTON, ACETATE_M),
    "[M+Hac-H]-": (-PROTON, ACETATE_M),
    "[M+Cl]-": (-PROTON, CL_M),
}

# Functional-group-gated 0-cut neutral losses: (loss_mass_da, SMARTS_list, bde_cost)
_NL_SPECS: tuple[tuple[float, tuple[str, ...], float], ...] = (
    (18.010565, ("[OX2H]",), 0.65),                                          # -H2O (hydroxyl/carboxylic)
    (36.021130, ("[OX2H]",), 1.30),                                          # -2 H2O (requires >=2 OH)
    (27.994915, ("[#6]=[OX1]",), 0.90),                                      # -CO (carbonyl)
    (43.989829, ("[CX3](=O)[OX2H1]", "[CX3](=O)[OX2][#6]"), 0.80),           # -CO2 (acid/ester/lactone)
    (17.026549, ("[NX3;H2,H1,H3+]",), 0.70),                                 # -NH3 (amine/amide)
    (32.026215, ("[OX2][CH3]",), 0.85),                                      # -CH3OH (methoxy)
    (46.005479, ("[CX3](=O)[OX2H1]", "[CX3H1](=O)[OX2]"), 0.85),             # -HCOOH
    (42.010565, ("[CH3][CX3](=O)[OX2,NX3]",), 0.85),                         # -C2H2O (ketene from acetyl)
    (
        162.052823,
        (
            "[OX2]C1O[CH](CO)[CH](O)[CH](O)[CH]1O",
            "[OX2][CH]1O[CH]([CH2][OX2])[CH]([OX2])[CH]([OX2])[CH]1[OX2]",
        ),
        0.75,
    ),                                                                       # -Hexose
    (146.057909, ("[OX2][CH]1O[CH]([CH3])[CH]([OX2])[CH]([OX2])[CH]1[OX2]",), 0.75),  # -Deoxyhexose
    (132.042259, ("[OX2][CH]1O[CH2][CH]([OX2])[CH]([OX2])[CH]1[OX2]",), 0.75),        # -Pentose
)

_TLS = threading.local()
_WARMUP_LOCK = threading.Lock()
_WARMED: bool = False

# Pre-computed monoisotopic mass table indexed by atomic number `Z` (0='*', 1..118)
# avoids per-atom `GetSymbol()` + dict lookup under the GIL and matches `AMU` bit-for-bit.
_PT_INIT = Chem.GetPeriodicTable()
_AMU_BY_Z = np.zeros(120, dtype=np.float64)
_AMU_BY_Z[0] = float(_PT_INIT.GetMostCommonIsotopeMass(0))
for _z_init in range(1, 119):
    _sym_init = _PT_INIT.GetElementSymbol(_z_init)
    _AMU_BY_Z[_z_init] = float(AMU.get(_sym_init, _PT_INIT.GetMostCommonIsotopeMass(_z_init)))

DEFAULT_TOL_DA: float = 0.005
DEFAULT_BDE_ALPHA: float = 0.55
DEFAULT_D3_WEIGHTS: tuple[float, float, float, float] = (1.0, 1.0, 0.6, 0.3)
DEFAULT_MAX_SPECS: int = 12
_HT_SIZE: int = 32768


def _get_thread_nl_pats() -> list[tuple[float, list[Any], float]]:
    pats = getattr(_TLS, "nl_pats", None)
    if pats is None:
        pats = [(m_nl, [Chem.MolFromSmarts(sm) for sm in sms], cst) for m_nl, sms, cst in _NL_SPECS]
        _TLS.nl_pats = pats
    return pats


def _get_thread_ht_bufs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reusable per-thread open-addressing hash-table buffers (zero per-molecule alloc!)."""
    bufs = getattr(_TLS, "ht_bufs", None)
    if bufs is None:
        bufs = (
            np.full(_HT_SIZE, -1, dtype=np.int64),
            np.empty(_HT_SIZE, dtype=np.int8),
            np.empty(_HT_SIZE, dtype=np.float32),
            np.empty(_HT_SIZE, dtype=np.float64),
            np.empty(_HT_SIZE, dtype=np.float64),
            np.empty(_HT_SIZE, dtype=np.int32),
        )
        _TLS.ht_bufs = bufs
    return bufs


def _get_carriers(adduct: str, mode: int) -> tuple[float, ...]:
    c = CARRIERS.get(adduct)
    if c is not None:
        return c
    if adduct.endswith("-"):
        return (-PROTON,)
    if adduct.endswith("+"):
        return (PROTON,)
    return (PROTON,) if mode > 0 else (-PROTON,)


@njit(nogil=True)
def _uf_find(parent: np.ndarray, a: int) -> int:
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


@njit(nogil=True)
def _emit_bde(
    n: int,
    w: np.ndarray,
    ea: np.ndarray,
    eb: np.ndarray,
    removed: np.ndarray,
    parent: np.ndarray,
    acc: np.ndarray,
    out_m: np.ndarray,
    out_k: np.ndarray,
    out_c: np.ndarray,
    cnt: int,
    k: int,
    cost: float,
) -> int:
    for a in range(n):
        parent[a] = a
        acc[a] = 0.0
    ncomp = n
    nb = ea.shape[0]
    for e in range(nb):
        if removed[e]:
            continue
        ra = _uf_find(parent, ea[e])
        rb = _uf_find(parent, eb[e])
        if ra != rb:
            parent[ra] = rb
            ncomp -= 1
    if ncomp < 2:
        return cnt
    for a in range(n):
        r = _uf_find(parent, a)
        acc[r] += w[a]
    for a in range(n):
        if parent[a] == a:
            out_m[cnt] = acc[a]
            out_k[cnt] = k
            out_c[cnt] = cost
            cnt += 1
    return cnt


@njit(nogil=True)
def _enumerate_bde(
    n: int,
    w: np.ndarray,
    ea: np.ndarray,
    eb: np.ndarray,
    ecost: np.ndarray,
    max_breaks: int,
    base_comp: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nb = ea.shape[0]
    n2 = nb * (nb - 1) // 2 if max_breaks >= 2 else 0
    n3 = nb * (nb - 1) * (nb - 2) // 6 if max_breaks >= 3 else 0
    cap = base_comp + (base_comp + 1) * nb + (base_comp + 2) * n2 + (base_comp + 3) * n3 + 16
    out_m = np.empty(cap, np.float64)
    out_k = np.empty(cap, np.int8)
    out_c = np.empty(cap, np.float32)
    parent = np.empty(n, np.int64)
    acc = np.empty(n, np.float64)
    removed = np.zeros(nb, np.bool_)
    cnt = 0
    for i in range(nb):
        removed[i] = True
        ci = ecost[i]
        cnt = _emit_bde(n, w, ea, eb, removed, parent, acc, out_m, out_k, out_c, cnt, 1, ci)
        if max_breaks >= 2:
            for j in range(i + 1, nb):
                removed[j] = True
                cij = ci + ecost[j]
                cnt = _emit_bde(n, w, ea, eb, removed, parent, acc, out_m, out_k, out_c, cnt, 2, cij)
                if max_breaks >= 3:
                    for l in range(j + 1, nb):
                        removed[l] = True
                        cnt = _emit_bde(
                            n, w, ea, eb, removed, parent, acc, out_m, out_k, out_c, cnt, 3, cij + ecost[l]
                        )
                        removed[l] = False
                removed[j] = False
        removed[i] = False
    return out_m[:cnt], out_k[:cnt], out_c[:cnt]


@njit(nogil=True)
def _ht_insert_occ(
    ht_key: np.ndarray,
    ht_mk: np.ndarray,
    ht_mc: np.ndarray,
    ht_fmk: np.ndarray,
    ht_fmc: np.ndarray,
    occ: np.ndarray,
    n_occ: int,
    mask: int,
    m: float,
    k: int,
    c: np.float32,
) -> int:
    """Insert `(mass, depth, bde_cost)` into reusable open-addressing hash table keyed by `rint(m * 1e5)`."""
    ki = np.int64(np.rint(m * 100000.0))
    h = int((np.uint64(ki) * np.uint64(11400714819323198485)) >> np.uint64(48)) & mask
    for _ in range(mask + 1):
        ek = ht_key[h]
        if ek == -1:
            if n_occ >= mask:
                return n_occ
            ht_key[h] = ki
            ht_mk[h] = k
            ht_mc[h] = c
            ht_fmk[h] = m
            ht_fmc[h] = m
            occ[n_occ] = h
            return n_occ + 1
        if ek == ki:
            if k < ht_mk[h]:
                ht_mk[h] = k
                ht_fmk[h] = m
            if c < ht_mc[h]:
                ht_mc[h] = c
                ht_fmc[h] = m
            return n_occ
        h = (h + 1) & mask
    return n_occ


@njit(nogil=True)
def _tarjan_from_roots(
    n: int,
    w: np.ndarray,
    head: np.ndarray,
    to: np.ndarray,
    eid: np.ndarray,
    nxt: np.ndarray,
    ecost: np.ndarray,
    skip1: int,
    skip2: int,
    min_eid: int,
    k_val: int,
    base_cost: np.float32,
    r0: int,
    r1: int,
    timer: int,
    record_comp: bool,
    comp_id: np.ndarray,
    comp_m_out: np.ndarray,
    disc: np.ndarray,
    low: np.ndarray,
    sub_m: np.ndarray,
    pe: np.ndarray,
    stk_u: np.ndarray,
    stk_it: np.ndarray,
    stk_p: np.ndarray,
    stk_e: np.ndarray,
    br_m: np.ndarray,
    br_e: np.ndarray,
    ht_key: np.ndarray,
    ht_mk: np.ndarray,
    ht_mc: np.ndarray,
    ht_fmk: np.ndarray,
    ht_fmc: np.ndarray,
    occ: np.ndarray,
    n_occ: int,
    ht_mask: int,
) -> tuple[int, int]:
    """Iterative Tarjan bridge DFS from endpoints `(r0, r1)` on `G \\ {skip1, skip2}` (zero alloc, nogil)."""
    base_t = timer
    cid = 0
    for ri in range(2):
        root = r0 if ri == 0 else r1
        if root < 0 or disc[root] > base_t:
            continue
        top = 0
        timer += 1
        disc[root] = timer
        low[root] = timer
        sub_m[root] = w[root]
        pe[root] = -1
        if record_comp:
            comp_id[root] = cid
        stk_u[0] = root
        stk_it[0] = head[root]
        stk_p[0] = -1
        stk_e[0] = -1
        n_br = 0
        while top >= 0:
            u = stk_u[top]
            it = stk_it[top]
            if it != -1:
                stk_it[top] = nxt[it]
                e = eid[it]
                if e == skip1 or e == skip2 or e == pe[u]:
                    continue
                v = to[it]
                if disc[v] <= base_t:
                    timer += 1
                    disc[v] = timer
                    low[v] = timer
                    sub_m[v] = w[v]
                    pe[v] = e
                    if record_comp:
                        comp_id[v] = cid
                    top += 1
                    stk_u[top] = v
                    stk_it[top] = head[v]
                    stk_p[top] = u
                    stk_e[top] = e
                else:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                p = stk_p[top]
                e_up = stk_e[top]
                top -= 1
                if p != -1:
                    sub_m[p] += sub_m[u]
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > disc[p] and e_up >= min_eid:
                        br_m[n_br] = sub_m[u]
                        br_e[n_br] = e_up
                        n_br += 1
        comp_m = sub_m[root]
        if record_comp:
            comp_m_out[cid] = comp_m
            cid += 1
        for bi in range(n_br):
            sm = br_m[bi]
            c = np.float32(base_cost + ecost[br_e[bi]])
            n_occ = _ht_insert_occ(ht_key, ht_mk, ht_mc, ht_fmk, ht_fmc, occ, n_occ, ht_mask, sm, k_val, c)
            n_occ = _ht_insert_occ(ht_key, ht_mk, ht_mc, ht_fmk, ht_fmc, occ, n_occ, ht_mask, comp_m - sm, k_val, c)
    return timer, n_occ


@njit(nogil=True)
def _enumerate_and_dedup_connected(
    n: int,
    w: np.ndarray,
    ea_in: np.ndarray,
    eb_in: np.ndarray,
    ec_in: np.ndarray,
    max_breaks: int,
    tot_m: float,
    ht_key: np.ndarray,
    ht_mk: np.ndarray,
    ht_mc: np.ndarray,
    ht_fmk: np.ndarray,
    ht_fmc: np.ndarray,
    occ: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Core/Leaf Tarjan-Bridge + in-Numba Hash-Table dedup for connected molecules (`npieces == 1`).

    Theorem (exact for all positive edge costs): Any new connected component created by removing
    edge `e_k` (`e_1 < ... < e_k`) from `G \\ {e_1..e_{k-1}}` requires `e_k` to be a bridge of
    `G \\ {e_1..e_{k-1}}`. Partitioning bonds into `[0..nb_core-1]` core bonds and `[nb_core..nb-1]`
    pendant leaf bonds handles all leaf pairs/triples in O(1) without DFS and restricts k=3 DFS to
    core-core pairs `(i, j)`. Produces identical min-k levels and min-BDE tables to brute-force UF.
    """
    nb = ea_in.shape[0]
    ht_mask = ht_key.shape[0] - 1
    n_occ = 0
    n_occ = _ht_insert_occ(ht_key, ht_mk, ht_mc, ht_fmk, ht_fmc, occ, n_occ, ht_mask, tot_m, 0, np.float32(0.0))

    if nb == 1:
        c0 = np.float32(ec_in[0])
        n_occ = _ht_insert_occ(ht_key, ht_mk, ht_mc, ht_fmk, ht_fmc, occ, n_occ, ht_mask, w[0], 1, c0)
        n_occ = _ht_insert_occ(ht_key, ht_mk, ht_mc, ht_fmk, ht_fmc, occ, n_occ, ht_mask, w[1], 1, c0)
    else:
        deg = np.zeros(n, np.int32)
        for e in range(nb):
            deg[ea_in[e]] += 1
            deg[eb_in[e]] += 1

        nb_core = 0
        for e in range(nb):
            if deg[ea_in[e]] > 1 and deg[eb_in[e]] > 1:
                nb_core += 1

        ea = np.empty(nb, np.int32)
        eb = np.empty(nb, np.int32)
        ecost = np.empty(nb, np.float32)
        n_leaf = nb - nb_core
        leaf_parent = np.empty(n_leaf, np.int32)
        leaf_w = np.empty(n_leaf, np.float64)
        leaf_c = np.empty(n_leaf, np.float32)
        pc = 0
        pl = 0
        for e in range(nb):
            u = ea_in[e]
            v = eb_in[e]
            cv = ec_in[e]
            if deg[u] > 1 and deg[v] > 1:
                ea[pc] = u
                eb[pc] = v
                ecost[pc] = cv
                pc += 1
            else:
                idx = nb_core + pl
                ea[idx] = u
                eb[idx] = v
                ecost[idx] = cv
                if deg[u] == 1:
                    leaf_parent[pl] = v
                    leaf_w[pl] = w[u]
                    leaf_c[pl] = cv
                else:
                    leaf_parent[pl] = u
                    leaf_w[pl] = w[v]
                    leaf_c[pl] = cv
                pl += 1

        head = np.full(n, -1, np.int32)
        to = np.empty(2 * nb, np.int32)
        eid = np.empty(2 * nb, np.int32)
        nxt = np.empty(2 * nb, np.int32)
        for e in range(nb):
            u = ea[e]
            v = eb[e]
            i0 = 2 * e
            to[i0] = v
            eid[i0] = e
            nxt[i0] = head[u]
            head[u] = i0
            i1 = i0 + 1
            to[i1] = u
            eid[i1] = e
            nxt[i1] = head[v]
            head[v] = i1

        disc = np.zeros(n, np.int32)
        low = np.empty(n, np.int32)
        sub_m = np.empty(n, np.float64)
        pe = np.empty(n, np.int32)
        stk_u = np.empty(n, np.int32)
        stk_it = np.empty(n, np.int32)
        stk_p = np.empty(n, np.int32)
        stk_e = np.empty(n, np.int32)
        br_m = np.empty(n, np.float64)
        br_e = np.empty(n, np.int32)
        comp_id = np.empty(n, np.int32)
        comp_m_out = np.empty(2, np.float64)
        timer = 0
        need_comp = (max_breaks >= 3) and (n_leaf >= 2)

        # k = 1: single Tarjan DFS on connected G
        timer, n_occ = _tarjan_from_roots(
            n, w, head, to, eid, nxt, ecost, -1, -1, 0, 1, np.float32(0.0), 0, -1, timer,
            False, comp_id, comp_m_out, disc, low, sub_m, pe, stk_u, stk_it, stk_p, stk_e, br_m, br_e,
            ht_key, ht_mk, ht_mc, ht_fmk, ht_fmc, occ, n_occ, ht_mask,
        )

        if max_breaks >= 2:
            for i in range(nb_core):
                ci = ecost[i]
                timer, n_occ = _tarjan_from_roots(
                    n, w, head, to, eid, nxt, ecost, i, -1, i + 1, 2, ci, int(ea[i]), int(eb[i]), timer,
                    need_comp, comp_id, comp_m_out, disc, low, sub_m, pe, stk_u, stk_it, stk_p, stk_e, br_m, br_e,
                    ht_key, ht_mk, ht_mc, ht_fmk, ht_fmc, occ, n_occ, ht_mask,
                )
                if max_breaks >= 3:
                    for j in range(i + 1, nb_core):
                        cij_c = np.float32(ci + ecost[j])
                        timer, n_occ = _tarjan_from_roots(
                            n, w, head, to, eid, nxt, ecost, i, j, j + 1, 3, cij_c, int(ea[j]), int(eb[j]), timer,
                            False, comp_id, comp_m_out, disc, low, sub_m, pe, stk_u, stk_it, stk_p, stk_e, br_m, br_e,
                            ht_key, ht_mk, ht_mc, ht_fmk, ht_fmc, occ, n_occ, ht_mask,
                        )
                    if n_leaf >= 2:
                        for lj in range(n_leaf - 1):
                            cj = comp_id[leaf_parent[lj]]
                            mj = comp_m_out[cj] - leaf_w[lj]
                            cij = np.float32(ci + leaf_c[lj])
                            for ll in range(lj + 1, n_leaf):
                                if comp_id[leaf_parent[ll]] == cj:
                                    n_occ = _ht_insert_occ(
                                        ht_key, ht_mk, ht_mc, ht_fmk, ht_fmc, occ, n_occ, ht_mask,
                                        mj - leaf_w[ll], 3, np.float32(cij + leaf_c[ll]),
                                    )

            if n_leaf >= 2:
                for li in range(n_leaf - 1):
                    mi = tot_m - leaf_w[li]
                    ci_l = leaf_c[li]
                    for lj in range(li + 1, n_leaf):
                        mij = mi - leaf_w[lj]
                        cij_l = np.float32(ci_l + leaf_c[lj])
                        n_occ = _ht_insert_occ(
                            ht_key, ht_mk, ht_mc, ht_fmk, ht_fmc, occ, n_occ, ht_mask,
                            mij, 2, cij_l,
                        )
                        if max_breaks >= 3:
                            for ll in range(lj + 1, n_leaf):
                                n_occ = _ht_insert_occ(
                                    ht_key, ht_mk, ht_mc, ht_fmk, ht_fmc, occ, n_occ, ht_mask,
                                    mij - leaf_w[ll], 3, np.float32(cij_l + leaf_c[ll]),
                                )

    c0 = c1 = c2 = c3 = 0
    for idx in range(n_occ):
        kv = ht_mk[occ[idx]]
        if kv == 0:
            c0 += 1
        elif kv == 1:
            c1 += 1
        elif kv == 2:
            c2 += 1
        elif kv == 3:
            c3 += 1

    fm_c = np.empty(n_occ, np.float64)
    fc_s = np.empty(n_occ, np.float32)
    lv0 = np.empty(c0, np.float64)
    lv1 = np.empty(c1, np.float64)
    lv2 = np.empty(c2, np.float64)
    lv3 = np.empty(c3, np.float64)
    p0 = p1 = p2 = p3 = 0
    for idx in range(n_occ):
        h = occ[idx]
        fm_c[idx] = ht_fmc[h]
        fc_s[idx] = ht_mc[h]
        kv = ht_mk[h]
        if kv == 0:
            lv0[p0] = ht_fmk[h]
            p0 += 1
        elif kv == 1:
            lv1[p1] = ht_fmk[h]
            p1 += 1
        elif kv == 2:
            lv2[p2] = ht_fmk[h]
            p2 += 1
        elif kv == 3:
            lv3[p3] = ht_fmk[h]
            p3 += 1
        # Reset ONLY touched slot so buffer stays pristine for next molecule!
        ht_key[h] = -1

    om = np.argsort(fm_c)
    fm_c_s = np.empty(n_occ, np.float64)
    fc_s_s = np.empty(n_occ, np.float32)
    for i in range(n_occ):
        ii = om[i]
        fm_c_s[i] = fm_c[ii]
        fc_s_s[i] = fc_s[ii]
    lv0.sort()
    lv1.sort()
    lv2.sort()
    lv3.sort()
    return lv0, lv1, lv2, lv3, fm_c_s, fc_s_s


@njit(nogil=True)
def _score_bde_spec_numba(
    fm_c: np.ndarray,
    fc_s: np.ndarray,
    q: np.ndarray,
    ns: int,
    npk: int,
    iw: np.ndarray,
    tol: float,
    alpha: float,
    use_gauss: bool,
) -> float:
    best = np.zeros(npk, np.float64)
    nf = fm_c.shape[0]
    if nf == 0:
        return 0.0
    for si in range(ns):
        off = si * npk
        for pi in range(npk):
            qv = q[off + pi]
            lo = np.searchsorted(fm_c, qv - tol)
            if lo < nf:
                for fi in range(lo, nf):
                    diff = fm_c[fi] - qv
                    if diff > tol:
                        break
                    if diff < -tol:
                        continue
                    wt = math.exp(-alpha * fc_s[fi])
                    if use_gauss:
                        r = diff / tol
                        wt = wt * (0.75 + 0.25 * math.exp(-2.0 * r * r))
                    if wt > best[pi]:
                        best[pi] = wt
    tot = 0.0
    for pi in range(npk):
        tot += iw[pi] * best[pi]
    return tot


@njit(nogil=True)
def _score_d3_spec_numba(
    lv0: np.ndarray,
    lv1: np.ndarray,
    lv2: np.ndarray,
    lv3: np.ndarray,
    w0: float,
    w1: float,
    w2: float,
    w3: float,
    q: np.ndarray,
    ns: int,
    npk: int,
    iw: np.ndarray,
    tol: float,
) -> float:
    """Exact bit-for-bit Numba port of `score_levels_spec(levels[:4], (1.0, 1.0, 0.6, 0.3), ...)`."""
    best = np.zeros(npk, np.float64)
    n0 = lv0.shape[0]
    n1 = lv1.shape[0]
    n2 = lv2.shape[0]
    n3 = lv3.shape[0]
    for pi in range(npk):
        b = 0.0
        # Level 0 (highest weight 1.0)
        if n0 > 0 and w0 > b:
            for si in range(ns):
                qv = q[si * npk + pi]
                lo = np.searchsorted(lv0, qv - tol)
                if lo < n0 and lv0[lo] <= qv + tol:
                    b = w0
                    break
        # Level 1 (weight 1.0)
        if n1 > 0 and w1 > b:
            for si in range(ns):
                qv = q[si * npk + pi]
                lo = np.searchsorted(lv1, qv - tol)
                if lo < n1 and lv1[lo] <= qv + tol:
                    b = w1
                    break
        # Level 2 (weight 0.6)
        if n2 > 0 and w2 > b:
            for si in range(ns):
                qv = q[si * npk + pi]
                lo = np.searchsorted(lv2, qv - tol)
                if lo < n2 and lv2[lo] <= qv + tol:
                    b = w2
                    break
        # Level 3 (weight 0.3)
        if n3 > 0 and w3 > b:
            for si in range(ns):
                qv = q[si * npk + pi]
                lo = np.searchsorted(lv3, qv - tol)
                if lo < n3 and lv3[lo] <= qv + tol:
                    b = w3
                    break
        best[pi] = b
    tot = 0.0
    for pi in range(npk):
        tot += iw[pi] * best[pi]
    return tot


def build_cand_frag_pack(smi: str) -> dict[str, Any] | None:
    """Build deterministic `MAGMa_BDE_NL` & `MAGMa_D3` lookup tables once per unique SMILES.

    Thread-safe (uses thread-local RDKit SMARTS objects, thread-local hash-table buffers, and
    `nogil=True` Numba Core/Leaf Tarjan-Bridge enumeration). Pre-merges and sorts `fm_nl`/`fc_nl`
    once so scoring is zero-allocation per spectrum.
    """
    if not isinstance(smi, str) or not smi:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    n = mol.GetNumAtoms()
    w = np.empty(n, np.float64)
    is_c = [False] * n
    amu_z = _AMU_BY_Z
    n_amu = len(amu_z)
    hm = H_M
    pt = None
    for a in mol.GetAtoms():
        idx = a.GetIdx()
        z = a.GetAtomicNum()
        is_c[idx] = z == 6
        if 0 <= z < n_amu:
            am = amu_z[z]
        else:
            if pt is None:
                pt = Chem.GetPeriodicTable()
            sym = a.GetSymbol()
            am = AMU.get(sym, pt.GetMostCommonIsotopeMass(sym))
        w[idx] = am + a.GetTotalNumHs() * hm

    nb = mol.GetNumBonds()
    ea = np.empty(nb, np.int64)
    eb = np.empty(nb, np.int64)
    ec = np.empty(nb, np.float32)
    for bi, bond in enumerate(mol.GetBonds()):
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        ea[bi] = u
        eb[bi] = v
        if bond.GetIsAromatic() or bond.GetBondTypeAsDouble() >= 1.9:
            ec[bi] = 2.5
        elif bond.IsInRing():
            ec[bi] = 1.5 if (is_c[u] and is_c[v]) else 1.1
        else:
            ec[bi] = 1.0 if (is_c[u] and is_c[v]) else 0.7

    npieces = 1 if ("." not in smi) else len(Chem.GetMolFrags(mol))
    tot_m = float(w.sum())
    mb = 3 if nb <= 38 else (2 if nb <= 105 else 1)

    if nb == 0:
        levels_k = [
            np.array([tot_m], dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
        ]
        fm_c = np.array([tot_m], dtype=np.float64)
        fc_s = np.array([0.0], dtype=np.float32)
    elif npieces == 1:
        lv0, lv1, lv2, lv3, fm_c, fc_s = _enumerate_and_dedup_connected(
            n, w, ea, eb, ec, mb, tot_m, *_get_thread_ht_bufs()
        )
        levels_k = [lv0, lv1, lv2, lv3]
    else:
        # Disconnected multi-fragment salt fallback: exact Union-Find enumeration
        fm, fk, fc = _enumerate_bde(n, w, ea, eb, ec, mb, npieces)
        fm = np.concatenate([np.array([tot_m], np.float64), fm])
        fk = np.concatenate([np.array([0], np.int8), fk])
        fc = np.concatenate([np.array([0.0], np.float32), fc])
        key = np.round(fm, 5)
        ord_k = np.lexsort((fk, key))
        kk_s, fm_k, fk_s = key[ord_k], fm[ord_k], fk[ord_k]
        f1 = np.ones(len(kk_s), np.bool_)
        f1[1:] = kk_s[1:] != kk_s[:-1]
        fm_k, fk_s = fm_k[f1], fk_s[f1]
        levels_k = [np.ascontiguousarray(np.sort(fm_k[fk_s == lvl]), dtype=np.float64) for lvl in range(4)]

        ord_c = np.lexsort((fc, key))
        kc_s, fm_c, fc_s = key[ord_c], fm[ord_c], fc[ord_c]
        f2 = np.ones(len(kc_s), np.bool_)
        f2[1:] = kc_s[1:] != kc_s[:-1]
        fm_c, fc_s = fm_c[f2], fc_s[f2]
        o_m = np.argsort(fm_c)
        fm_c = np.ascontiguousarray(fm_c[o_m], dtype=np.float64)
        fc_s = np.ascontiguousarray(fc_s[o_m], dtype=np.float32)

    # Functional-group-gated 0-cut neutral losses (thread-local SMARTS!)
    nl_pats = _get_thread_nl_pats()
    nl_masses: list[float] = []
    nl_costs: list[float] = []
    for idx_nl, (m_nl, pats, cst) in enumerate(nl_pats):
        if tot_m - m_nl < 40.0:
            continue
        matched = False
        if idx_nl == 1:  # -2 H2O requires >= 2 OH groups
            oh_matches = mol.GetSubstructMatches(pats[0])
            matched = len(oh_matches) >= 2
        else:
            for pt_m in pats:
                if pt_m is not None and mol.HasSubstructMatch(pt_m):
                    matched = True
                    break
        if matched:
            nl_masses.append(tot_m - m_nl)
            nl_costs.append(cst)

    if nl_masses:
        nl_m_arr = np.array(nl_masses, np.float64)
        nl_c_arr = np.array(nl_costs, np.float32)
        om_nl = np.argsort(nl_m_arr)
        nl_m_arr, nl_c_arr = nl_m_arr[om_nl], nl_c_arr[om_nl]
        fm_all = np.concatenate([fm_c, nl_m_arr])
        fc_all = np.concatenate([fc_s, nl_c_arr])
        om_all = np.argsort(fm_all)
        fm_nl = np.ascontiguousarray(fm_all[om_all], dtype=np.float64)
        fc_nl = np.ascontiguousarray(fc_all[om_all], dtype=np.float32)
    else:
        nl_m_arr = np.zeros(0, np.float64)
        nl_c_arr = np.zeros(0, np.float32)
        fm_nl = fm_c
        fc_nl = fc_s

    formula = rdMolDescriptors.CalcMolFormula(mol)
    return {
        "levels_k": levels_k,
        "fm_c": fm_c,
        "fc_s": fc_s,
        "nl_m": nl_m_arr,
        "nl_c": nl_c_arr,
        "fm_nl": fm_nl,
        "fc_nl": fc_nl,
        "n_bonds": nb,
        "formula": formula,
    }


def prep_spec_magma(sp: dict[str, Any]) -> dict[str, Any] | None:
    """Prepare one MS/MS spectrum dict (`mz`, `it`, `adduct`, `mode`) for `MAGMa_BDE_NL` & `MAGMa_D3`."""
    raw_mz = sp.get("mz")
    raw_it = sp.get("it")
    if raw_mz is None or raw_it is None:
        return None
    mz = np.asarray(raw_mz, np.float64).ravel()
    it = np.asarray(raw_it, np.float64).ravel()
    if len(mz) == 0 or len(mz) != len(it):
        return None
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    mode = int(sp.get("mode", 1))
    ad_raw = sp.get("adduct")
    adduct = str(ad_raw).strip() if ad_raw is not None else ("[M+H]+" if mode > 0 else "[M-H]-")
    cars = _get_carriers(adduct, mode)

    iw_lin = np.ascontiguousarray(it / max(float(it.sum()), 1e-12), dtype=np.float64)
    sq = np.sqrt(it)
    iw_sq = np.ascontiguousarray(sq / max(float(sq.sum()), 1e-12), dtype=np.float64)

    sh_sym = np.array([car + dh * H_M for car in cars for dh in (-2, -1, 0, 1, 2, 3)], np.float64)
    sh_pol = np.array(
        [car + dh * H_M for car in cars for dh in ((-2, -1, 0, 1, 2, 3) if mode > 0 else (-3, -2, -1, 0, 1, 2))],
        np.float64,
    )
    q_sym = np.ascontiguousarray((mz[None, :] - sh_sym[:, None]).ravel(), dtype=np.float64)
    q_pol = np.ascontiguousarray((mz[None, :] - sh_pol[:, None]).ravel(), dtype=np.float64)
    return {
        "npk": int(len(mz)),
        "iw_lin": iw_lin,
        "iw_sq": iw_sq,
        "q_sym": q_sym,
        "ns_sym": int(len(sh_sym)),
        "q_pol": q_pol,
        "ns_pol": int(len(sh_pol)),
    }


def score_candidate_on_preps(
    pack: dict[str, Any],
    preps: Sequence[dict[str, Any]],
    *,
    tol: float = DEFAULT_TOL_DA,
    alpha: float = DEFAULT_BDE_ALPHA,
    d3_weights: tuple[float, float, float, float] = DEFAULT_D3_WEIGHTS,
) -> tuple[float, float]:
    """Score one candidate frag pack across a molecule's prepared spectra -> `(magma_bde_nl_raw, magma_d3_raw)`."""
    n_sp = len(preps)
    if n_sp == 0:
        return float("nan"), float("nan")
    fm_nl = pack["fm_nl"]
    fc_nl = pack["fc_nl"]
    lv0, lv1, lv2, lv3 = pack["levels_k"]
    w0, w1, w2, w3 = d3_weights
    s_bn = 0.0
    s_d3 = 0.0
    for pr in preps:
        s_bn += _score_bde_spec_numba(
            fm_nl, fc_nl, pr["q_pol"], pr["ns_pol"], pr["npk"], pr["iw_sq"], tol, alpha, True
        )
        s_d3 += _score_d3_spec_numba(
            lv0, lv1, lv2, lv3, w0, w1, w2, w3, pr["q_sym"], pr["ns_sym"], pr["npk"], pr["iw_lin"], tol
        )
    inv_sp = 1.0 / float(n_sp)
    return float(s_bn * inv_sp), float(s_d3 * inv_sp)


def wf_znorm(vals: np.ndarray, forms: Sequence[str]) -> np.ndarray:
    """Within-formula z-normalization (zero mean, unit std inside each formula group >=2; 0.0 for singletons)."""
    arr = np.asarray(vals, dtype=np.float64)
    out = np.zeros(len(arr), dtype=np.float32)
    by_f: dict[str, list[int]] = {}
    for j, f in enumerate(forms):
        by_f.setdefault(str(f or ""), []).append(j)
    for idxs in by_f.values():
        if len(idxs) < 2:
            continue
        sub = arr[idxs]
        fin = np.isfinite(sub)
        if int(fin.sum()) < 2:
            continue
        sd = float(np.std(sub[fin]))
        if sd > 1e-6:
            mu = float(np.mean(sub[fin]))
            for gi in idxs:
                if np.isfinite(arr[gi]):
                    out[gi] = float((arr[gi] - mu) / sd)
    return out


def warmup_magma_numba() -> None:
    """Compile all Numba kernels once under a module lock (100% safe for concurrent callers)."""
    global _WARMED
    if _WARMED:
        return
    with _WARMUP_LOCK:
        if _WARMED:
            return
        # Connected path (`_enumerate_and_dedup_connected`, `_tarjan_from_roots`, `_ht_insert_occ`)
        pk = build_cand_frag_pack("CCOC(=O)c1ccccc1O")
        assert pk is not None
        # Disconnected salt fallback path (`_enumerate_bde`, `_emit_bde`, `_uf_find`)
        pk_salt = build_cand_frag_pack("CC(=O)O.[Na+]")
        assert pk_salt is not None
        pr = prep_spec_magma({"mz": [100.05, 138.03], "it": [0.5, 1.0], "mode": 1, "adduct": "[M+H]+"})
        assert pr is not None
        score_candidate_on_preps(pk, [pr])
        _WARMED = True


def _build_frag_pack_chunk(smis: list[str]) -> list[tuple[str, dict[str, Any] | None]]:
    return [(s, build_cand_frag_pack(s)) for s in smis]


def score_molecules_magma_batch(
    mol_specs: Sequence[Sequence[dict[str, Any]]],
    smis_per_mol: Sequence[Sequence[str]],
    forms_per_mol: Sequence[Sequence[str]] | None = None,
    *,
    workers: int = 4,
    max_specs: int = DEFAULT_MAX_SPECS,
    tol: float = DEFAULT_TOL_DA,
    alpha: float = DEFAULT_BDE_ALPHA,
    d3_weights: tuple[float, float, float, float] = DEFAULT_D3_WEIGHTS,
    frag_cache: dict[str, dict[str, Any] | None] | None = None,
) -> dict[str, list[np.ndarray]]:
    """Batch-score a list of molecules' candidate shortlists on CPU with `MAGMa_BDE_NL` & `MAGMa_D3`.

    Returns dict of per-molecule float32 arrays:
      - `"magma_bde_nl_raw"`, `"magma_bde_nl_wf_z"`
      - `"magma_d3_raw"`, `"magma_d3_wf_z"`
    """
    n_mols = len(mol_specs)
    assert len(smis_per_mol) == n_mols
    warmup_magma_numba()

    cache = frag_cache if frag_cache is not None else {}
    missing_smis = sorted({str(s) for lst in smis_per_mol for s in lst if s and str(s) not in cache})
    eff_w = max(1, int(workers))
    if missing_smis:
        if eff_w == 1 or len(missing_smis) < 32:
            for s in missing_smis:
                cache[s] = build_cand_frag_pack(s)
        else:
            # Coarse strided chunks avoid creating 15k+ Future objects & reduce GIL contention!
            n_chunks = min(len(missing_smis), eff_w * 8)
            chunks = [missing_smis[i::n_chunks] for i in range(n_chunks)]
            with ThreadPoolExecutor(max_workers=eff_w) as ex:
                for pairs in ex.map(_build_frag_pack_chunk, chunks):
                    for s, pk in pairs:
                        cache[s] = pk

    def _score_one(mi: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        smis = smis_per_mol[mi]
        nc = len(smis)
        bde_raw = np.full(nc, np.nan, dtype=np.float32)
        d3_raw = np.full(nc, np.nan, dtype=np.float32)
        preps = [p for p in (prep_spec_magma(sp) for sp in mol_specs[mi][:max_specs]) if p is not None]
        if preps and nc > 0:
            for j, s in enumerate(smis):
                pk = cache.get(str(s))
                if pk is None:
                    continue
                v_bn, v_d3 = score_candidate_on_preps(pk, preps, tol=tol, alpha=alpha, d3_weights=d3_weights)
                bde_raw[j] = v_bn
                d3_raw[j] = v_d3
        if forms_per_mol is not None:
            forms = [str(f or "") for f in forms_per_mol[mi]]
        else:
            forms = [
                (cache[str(s)]["formula"] if (str(s) in cache and cache[str(s)] is not None) else "")
                for s in smis
            ]
        bde_wf = wf_znorm(bde_raw, forms)
        d3_wf = wf_znorm(d3_raw, forms)
        return bde_raw, bde_wf, d3_raw, d3_wf

    def _score_chunk(idxs: list[int]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        return [_score_one(mi) for mi in idxs]

    if eff_w == 1 or n_mols < 16:
        rows = [_score_one(mi) for mi in range(n_mols)]
    else:
        n_chunks = min(n_mols, eff_w * 4)
        idx_chunks = [list(range(i, n_mols, n_chunks)) for i in range(n_chunks)]
        rows = [None] * n_mols  # type: ignore[list-item]
        with ThreadPoolExecutor(max_workers=eff_w) as ex:
            for idxs, res_ch in zip(idx_chunks, ex.map(_score_chunk, idx_chunks)):
                for mi, r in zip(idxs, res_ch):
                    rows[mi] = r

    return {
        "magma_bde_nl_raw": [r[0] for r in rows],
        "magma_bde_nl_wf_z": [r[1] for r in rows],
        "magma_d3_raw": [r[2] for r in rows],
        "magma_d3_wf_z": [r[3] for r in rows],
    }


__all__ = [
    "AMU",
    "CARRIERS",
    "DEFAULT_BDE_ALPHA",
    "DEFAULT_D3_WEIGHTS",
    "DEFAULT_MAX_SPECS",
    "DEFAULT_TOL_DA",
    "build_cand_frag_pack",
    "prep_spec_magma",
    "score_candidate_on_preps",
    "score_molecules_magma_batch",
    "warmup_magma_numba",
    "wf_znorm",
]
