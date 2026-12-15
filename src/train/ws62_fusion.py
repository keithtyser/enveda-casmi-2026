"""WS56 capture adapters. WS61 owns the reader blend, gate and Cell 5 transfers."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from ws62_common import WS57, WS61, load_overlay, load_ws57

FM_NAMES = {
    "r316": "r316_soup50", "nps": "nps_v14_soup50", "l11": "l11_v14_hard16",
    "l10": "l10_v15", "t7": "t7_v15",
}
PARENTS = {**dict.fromkeys(FM_NAMES, "V18"), "mist_xxl": "V20", "isocross_xxl": "V20"}
UPGRADES = ("V21-pure", "V21-soup")
INSTRUMENTS = {"oq": ("orb", "qtof"), "toq": ("tims", "orb", "qtof"), "tims": ("tims",)}
ARMS = ("primary", "l150", "t7")


@dataclass(frozen=True)
class Config:
    w_graft_c2: float = .15
    w_graft_c3: float = 1.20
    preserve_head_var: bool = True
    fm_p2s_tta: bool = True
    mist_tta: str = "oq"
    reader_weights: tuple[float, float, float] = (.65, .20, .15)
    base_rrf_blend: float = 0.
    fm_dir_weights: tuple[float, float] = (.5, .5)  # P2S, S2P
    iso_context: str = "all"
    native_slot: str | None = None  # single-slot ablations leave the other four on TTA


V21_0 = Config(w_graft_c3=1.80, preserve_head_var=False, fm_p2s_tta=False)
V21_1 = Config()


@dataclass(frozen=True)
class Expansion:
    source: str
    threshold: float
    legacy_his_context: bool = False


@dataclass
class Prediction:
    rr: float
    order: np.ndarray
    updated: dict
    p2_novel_mass_moved: list[float]
    n_promoted: int
    rescued: bool
    tail_context: str | None


def columns_for(slot: str, version: str) -> tuple[str, ...]:
    """Column order matches the serving passes, with no S2P instrument average."""
    if version != PARENTS[slot] and version not in UPGRADES:
        raise ValueError(f"Invalid reader {slot}={version}")
    variant = version.removeprefix("V21-")
    if slot in FM_NAMES:
        if version == "V18":
            return f"v18_{slot}_s2p", f"v18_{slot}_p2s", f"v18q_{slot}_p2s"
        prefix = f"v21fm_{variant}_{slot}"
        return tuple(f"{prefix}_{tag}" for tag in ("s2p", "p2s_tims", "p2s_qtof"))
    if slot == "mist_xxl":
        prefix = "m20" if version == "V20" else f"v21m_{variant}"
        return tuple(f"{prefix}_{tag}" for tag in INSTRUMENTS["toq"])
    prefix = "xxl20" if version == "V20" else f"v21xxl_{variant}"
    return tuple(f"{prefix}_{tag}" for tag in ("db", "all", "his64"))


def _capture(row: dict) -> dict:
    s = row["slate"]
    arms = []
    for name in ARMS:
        a = s["arms"][name]
        arms.append((a["weight"], dict(p2_full=a["p2"], p3_full=a["p3"], p_gate=a["p_gate"])))
    return dict(all_smis=list(s["smiles"]), in_db_full=np.asarray(s["in_db"], bool),
                arm_diags=arms, v13_keys=list(row["keys"][:len(s["smiles"])]),
                base_n=len(s["pre_optb_smis"]), final_sc=s["final_sc"], ch_sc=s["ch_sc"],
                sources=s["sources"], ertl_map=dict(zip(s["smiles"], s["ertl_scores"], strict=True)),
                gate_shift=.85, selective_r1_delta=math.log(2.))


def _tail(row: dict, expansion: Expansion | None) -> np.ndarray:
    if expansion is None:
        return np.empty(0, dtype=np.int64)
    if expansion.source == "his64":
        rank = row["his_rank"]
        return np.flatnonzero(row["is_his_extra"] & (rank >= 25) & (rank <= 64))
    if expansion.source == "regio":
        return np.flatnonzero(row["is_regio_extra"])
    raise ValueError(f"Unknown expansion {expansion.source}")


def _hits_rr(hits: np.ndarray) -> float:
    return 1. / (1 + int(hits.argmax())) if hits.any() else 0.


def incumbent_rr(row: dict, orders: np.ndarray) -> np.ndarray:
    """Score a matrix of unexpanded permutations, including pristine short-row padding."""
    matches = row["hits"][orders[:, :row["limit"]]]
    return np.where(matches.any(axis=1), 1. / (1 + matches.argmax(axis=1)), row["padding_rr"])


class Engine:
    def __init__(self, ws57_dir: Path = WS57, ws61_dir: Path = WS61):
        self.overlay = load_overlay(ws61_dir)
        self.pool = load_ws57(ws57_dir, "ws57_pool")
        self.replay = load_ws57(ws57_dir, "ws57_replay")
        self.grid = load_ws57(ws57_dir, "ws57_grid")
        self.stats = load_ws57(ws57_dir, "ws57_stats")
        if set(FM_NAMES.values()) != set(self.overlay._V18_FM_WEIGHTS):
            raise ValueError("Unexpected WS61 FM slots")

    def blend(self, row: dict, models: Mapping[str, str], cfg: Config,
              expansion: Expansion | None = None) -> dict:
        s, cols = row["slate"], row["cols"]
        n = len(s["smiles"])
        tail = _tail(row, expansion)
        db, sources = s["in_db"], list(s["sources"])
        if len(tail):
            db = np.r_[db, row["in_db"][tail]]
            sources.extend([[expansion.source] for _ in tail])

        def channel(name: str) -> np.ndarray:
            x = cols[name]
            if not len(tail):
                return x[:n]
            if expansion.source == "regio" and name in row.get("ws57_only", ()):
                raise ValueError(f"Missing regio pass for {name}. Rescore with --include-v18-v20")
            return np.concatenate((x[:n], x[tail]))

        fms = {}
        for slot, family in FM_NAMES.items():
            s2p, tims, qtof = columns_for(slot, models[slot])
            p2s = channel(tims)
            if cfg.fm_p2s_tta and cfg.native_slot != slot:
                p2s = .5 * (p2s + channel(qtof))
            fms[family] = p2s, channel(s2p)
        mist_cols = dict(zip(INSTRUMENTS["toq"], columns_for("mist_xxl", models["mist_xxl"]), strict=True))
        mist = np.mean([channel(mist_cols[i]) for i in INSTRUMENTS[cfg.mist_tta]], axis=0, dtype=np.float64)
        iso_db, iso_all, iso_his = columns_for("isocross_xxl", models["isocross_xxl"])
        xxl = cols[{"db": iso_db, "all": iso_all}[cfg.iso_context]][:n]
        context = None
        if len(tail):
            # WS61 uses the untouched incumbent logits and only the tail of the enlarged pass.
            if expansion.source == "his64":
                context = iso_his if expansion.legacy_his_context else iso_all + "his"
            else:
                context = iso_all + "regio"
            if context not in cols:
                raise ValueError(f"Missing {context}. Rescore with --include-regio --include-v18-v20")
            xxl = np.concatenate((xxl, cols[context][tail]))
        wf, wm, wx = cfg.reader_weights
        result = self.overlay.combine_v18_scores(
            db, sources, fms, mist, xxl, incumbent_n=n, cell5_expanded=bool(len(tail)),
            w_fm=wf, w_m15=wm, w_xxl_db=wx, w_xxl_nov=wx if cfg.iso_context == "all" else 0.,
            fm_dir_weights=cfg.fm_dir_weights)
        result.update(tail=tail, tail_context=context)
        return result

    def predict(self, row: dict, models: Mapping[str, str], cfg: Config,
                expansion: Expansion | None = None) -> Prediction:
        if row["slate"] is None:
            return Prediction(row["baseline"], np.empty(0, int), {}, [], 0, False, None)
        ov = self.overlay
        original = _capture(row)
        n = len(original["all_smis"])
        blend = self.blend(row, models, cfg, expansion)
        extras = [dict(smiles=row["smiles"][i], v13_key=row["keys"][i],
                       sources=[expansion.source], in_db=bool(row["in_db"][i])) for i in blend["tail"]]
        extended = ov._v19_extend_slate(original, extras, {}, None)
        updated = ov.update_v18_probabilities(
            extended, np.arange(n), blend["raw"], w_graft=cfg.w_graft_c3,
            w_graft_c2=cfg.w_graft_c2, w_graft_c3=cfg.w_graft_c3, gate_gamma=0.,
            preserve_head_var=cfg.preserve_head_var, base_rrf_blend=cfg.base_rrf_blend,
            enable_rrf_expand=False, z_fm=blend["z_fm"], scored=blend.get("scored"),
            his64_min_margin=expansion.threshold if expansion and expansion.source == "his64" else .75,
            cell5_regio_min_z=expansion.threshold if expansion and expansion.source == "regio" else .25,
            his64_max_mass=.35, cell5_regio_nov_cap=.25)
        if updated is extended:  # same no-op handling as _v21_replay_query
            updated = original
        moved = ov._v19_measure_p2(original, updated)
        if moved != [0., 0., 0.]:
            raise ValueError(f"Novel p2 changed for {row['molecule_id']}")
        promoted = len(updated["all_smis"]) - n
        indices = np.arange(n)
        if promoted:
            positions = {row["keys"][i]: i for i in blend["tail"]}
            indices = np.r_[indices, [positions[k] for k in updated["v13_keys"][n:]]]
        local = dict(in_db=updated["in_db_full"], ertl_scores=row["ertl_score"][indices])
        order = indices[self.replay.order(local, updated["final_sc"], updated["ch_sc"])]
        limit = row["limit"]
        rr = _hits_rr(row["hits"][order[:limit]])
        if len(order) < limit and not rr:
            if not promoted:
                rr = row["padding_rr"]
            else:
                padded = self.replay._pad_short([row["smiles"][i] for i in order],
                                                row["fusion_padding"], row["his_padding"])
                identities = map(self.pool.identity, padded[:limit])
                rr = next((1. / j for j, (key, comp) in enumerate(identities, 1)
                           if key in row["answer_keys"] and comp in row["compositions"]), 0.)
        rescued = (not row["hits"][:n].any() and not row["padding_rr"]
                   and bool(row["hits"][order[:limit]].any()))
        return Prediction(rr, order, updated, moved, promoted, rescued, blend["tail_context"])


def simulate_c3(row: dict) -> dict | None:
    """Mask DB credit only for queries where a generator also proposed a correct key."""
    s = row["slate"]
    if s is None:
        return None
    db = np.asarray(s["in_db"], bool)
    hits = row["hits"][:len(db)]
    generated = np.array([bool(set(names) - {"his"}) for names in s["sources"]])
    if not (hits & generated).any():
        return None
    remove = db & hits
    if not remove.any():
        return dict(row, db_truth_masked=False)
    sources = [set(names) - {"his"} if flag else names
               for flag, names in zip(remove, s["sources"], strict=True)]
    final, challenge = np.zeros((2, len(db)))
    arms = {}
    for name in ARMS:
        arm = s["arms"][name]
        p2 = np.where(remove, 0., arm["p2"])
        if not p2.sum():
            raise ValueError(f"No C2 support after masking {row['molecule_id']}")
        p2 /= p2.sum()
        arms[name] = dict(arm, p2=p2)
        w = arm["w_c2"]
        for dest, gate in ((final, w), (challenge, 2. * w / (1. + w))):
            dest += arm["weight"] * (gate * p2 + (1. - gate) * arm["p3"])
    masked = dict(s, in_db=db & ~remove, sources=sources, arms=arms,
                  final_sc=final, ch_sc=challenge)
    return dict(row, slate=masked, db_truth_masked=True)
