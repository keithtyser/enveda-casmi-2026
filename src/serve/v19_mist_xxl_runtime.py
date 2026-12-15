"""V19 MIST encoder, fold reader and candidate scoring. Requires only the bundled
v15_subform_utils, NumPy, RDKit and PyTorch. No training-pack or CUDA dependency.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from torch import nn
from torch.nn import functional as F

from v15_subform_utils import (
    CleanFPv1Generator, ContinuousMassFourier, FP_V1_DIM, M4K_DIM, N_ADDUCT15,
    PosCosEmbedder12, _make_bit_lut, _subset_formula_differences,
    assign_spectrum_subforms_v15, map_adduct_to_a14, parse_formula_elem12,
    prepare_formula_subgrid_v15,
)

RUN = "v19_mist_xxl_synth"
NS, TOKENS = 6, 64
MIN_COS = .9999
MAX_BYTES = 55_000_000
PEAKS = ("peak_forms", "peak_ints", "peak_types", "peak_ppm", "peak_mz", "peak_nl")
FIELDS = PEAKS + ("adduct14", "mode", "inst_id", "ce_ev")
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=M4K_DIM)
CLEAN = CleanFPv1Generator()


@lru_cache(maxsize=16384)
def packed_targets(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    formula = rdMolDescriptors.CalcMolFormula(mol)
    elem = parse_formula_elem12(formula)
    if elem is None:
        return None
    Chem.RemoveStereochemistry(mol)
    m4 = np.packbits(MORGAN.GetFingerprintAsNumPy(mol), bitorder="little")
    v1 = np.packbits(CLEAN.featurize_mol_bits(mol), bitorder="big")
    return m4, v1, formula, elem


def instrument_class(text):
    if not isinstance(text, str) or not text.strip():
        return 0
    s = text.lower().replace("-", "").replace(" ", "")
    if "tims" in s:
        return 1
    if any(x in s for x in ("orbitrap", "qft", "itft", "exactive", "fticr")):
        return 2
    if "tof" in s:
        return 3
    if any(x in s for x in ("qqq", "esiqq", "triple")):
        return 4
    if "iontrap" in s or s.endswith("it") or "esiit" in s:
        return 5
    return 7


def select_scans(specs):
    """Prefer monomers, alternating polarities and distinct collision energies."""
    scans = []
    for sp in specs:
        mz, it = (np.asarray(sp[k], dtype=np.float64) for k in ("mz", "it"))
        if mz.ndim != 1 or mz.shape != it.shape:
            raise ValueError("Mismatched m/z and intensity arrays")
        pmz = float(sp["prec_mz"])
        if not np.isfinite(pmz) or pmz <= 10 or not np.any(
                np.isfinite(it) & (it > 0) & (mz >= 12) & (mz <= pmz + 1.5)):
            continue
        mode = int(int(sp["mode"]) > 0)
        aid = map_adduct_to_a14(sp.get("adduct") or sp.get("adduct_str"),
                                sp.get("adduct_id"), mode)
        ce = sp.get("ce_ev")
        ce = float(ce) if ce is not None and 0 <= float(ce) <= 300 else -1.
        iid = sp.get("inst_id")
        if iid is None:
            iid = instrument_class(sp.get("instrument_type", sp.get("inst")))
        scans.append(dict(mz=mz, it=it, prec_mz=pmz, mode=mode, adduct14=aid,
                          inst_id=int(iid), ce_ev=ce))
    mono = [s for s in scans if s["adduct14"] >= 0]
    queues = [[], []]
    seen = set()
    repeats = [[], []]
    for s in mono or scans:
        mode = s["mode"]
        if s["adduct14"] < 0:
            s["adduct14"] = 0 if mode else 7
        cond = (mode, s["ce_ev"], s["adduct14"])
        (repeats if cond in seen else queues)[mode].append(s)
        seen.add(cond)
    chosen = []
    for pair in (queues, repeats):
        for i in range(max(map(len, pair))):
            for mode in (1, 0):
                if i < len(pair[mode]):
                    chosen.append(pair[mode][i])
                    if len(chosen) == NS:
                        return chosen
    return chosen


@lru_cache(maxsize=16)
def _grid(formula):
    elem = parse_formula_elem12(formula)
    if elem is None:
        raise ValueError(f"Unsupported formula {formula!r}")
    return elem, prepare_formula_subgrid_v15(elem)


def tokenize_scans(specs, formula):
    scans = select_scans(specs)
    if not scans:
        return None
    elem, grid = _grid(formula)
    rows = [assign_spectrum_subforms_v15(
        s["mz"], s["it"], s["prec_mz"], elem, grid, s["adduct14"], max_tokens=TOKENS
    )[:6] for s in scans]
    item = {k: np.stack(values) for k, values in zip(PEAKS, zip(*rows))}
    for k in FIELDS[len(PEAKS):]:
        item[k] = np.asarray([s[k] for s in scans], np.float32 if k == "ce_ev" else np.int64)
    return item


def collate_scans(items):
    counts = np.array([len(x["mode"]) for x in items])
    if not len(items) or counts.min() < 1 or counts.max() > NS:
        raise ValueError("Each molecule must have 1 to 6 scans")
    n = int(counts.max())
    batch = {"scan_mask": torch.from_numpy(np.arange(n) < counts[:, None])}
    for k in FIELDS:
        x = np.zeros((len(items), n, *items[0][k].shape[1:]), dtype=items[0][k].dtype)
        for i, row in enumerate(items):
            x[i, :counts[i]] = row[k]
        batch[k] = torch.from_numpy(x)
    return batch


@dataclass(frozen=True)
class Config:
    d_model: int = 896
    n_layers: int = 8
    n_heads: int = 14
    ffn_mult: int = 3
    emb_dim: int = 512
    head_dim: int = 384
    dropout: float = .1

    def __post_init__(self):
        if (min(self.d_model, self.n_heads, self.n_layers, self.ffn_mult,
                self.emb_dim, self.head_dim) < 1 or self.d_model % self.n_heads
                or not 0 <= self.dropout < 1):
            raise ValueError("Invalid MIST configuration")


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.up = nn.Linear(d, 2 * cfg.ffn_mult * d)
        self.down = nn.Linear(cfg.ffn_mult * d, d)

    def forward(self, x):
        gate, value = self.up(x).chunk(2, -1)
        return self.down(F.silu(gate) * value)


class PairwiseSubformLayer(nn.Module):
    """One independent attention layer. Pairwise subformula biases are shared across depth."""
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.heads = cfg.n_heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, bias, ffn):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype),
                                           dropout_p=self.drop.p if self.training else 0.)
        x = x + self.drop(self.out(y.transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(ffn(self.norm2(x)))


class MISTXXL(nn.Module):
    def __init__(self, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        d, h = cfg.d_model, cfg.head_dim
        self.form = PosCosEmbedder12()
        self.mass = ContinuousMassFourier()
        n_in = self.form.full_dim * 2 + self.mass.out_dim + 4 + 3 + N_ADDUCT15 + 2 + 8 + 1
        self.peak = nn.Sequential(nn.Linear(n_in, d), nn.LayerNorm(d), nn.GELU(),
                                  nn.Dropout(cfg.dropout), nn.Linear(d, d))
        # A scalar per head avoids materializing [B*NS,64,64,896] pair vectors.
        self.pair = nn.Sequential(nn.Linear(self.form.full_dim, 64), nn.GELU(),
                                  nn.Linear(64, cfg.n_heads))
        self.layers = nn.ModuleList(PairwiseSubformLayer(cfg) for _ in range(cfg.n_layers))
        # Alternate two feed-forward modules. Register each matrix exactly once.
        self.ffns = nn.ModuleList(SwiGLU(cfg) for _ in range(min(2, cfg.n_layers)))
        self.frag_gate = nn.Linear(d, 1)
        self.pool_norm = nn.LayerNorm(d)
        self.scan_gate = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 1))
        self.readout = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(cfg.dropout))
        self.m4k = nn.Linear(h, M4K_DIM)
        self.fpv1 = nn.Linear(h, FP_V1_DIM)
        self.spec = nn.Linear(d, cfg.emb_dim)
        self.mol = nn.Sequential(nn.Linear(M4K_DIM + FP_V1_DIM + 12, h), nn.LayerNorm(h),
                                 nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(h, cfg.emb_dim))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.)))
        self.iso_scale = nn.Parameter(torch.tensor(math.log(20.)))
        self.fp_rank_scale_m4 = nn.Parameter(torch.tensor(math.log(.15)))
        self.fp_rank_scale_v1 = nn.Parameter(torch.tensor(math.log(.08)))

    def encode_scans(self, x):
        types = x["peak_types"].long()
        forms = x["peak_forms"].int()
        assigned = (types == 1) | (types == 2)
        intensity = x["peak_ints"].float().clamp_min(0.)
        form = self.form(forms) * assigned[..., None]
        nl = self.form(forms[:, :1] - forms) * assigned[..., None]
        mass = self.mass(x["peak_mz"], x["peak_nl"])
        stats = torch.stack((intensity, intensity.log1p(), x["peak_ppm"].float() / 20), -1)
        cond = torch.cat([
            F.one_hot(x[k].long().clamp(0, n - 1), n).float()
            for k, n in (("adduct14", N_ADDUCT15), ("mode", 2), ("inst_id", 8))
        ] + [x["ce_ev"].float()[:, None].clamp(-1, 150) / 50], -1)
        inputs = torch.cat((form, nl, mass, F.one_hot(types, 4).float(), stats,
                            cond[:, None].expand(-1, types.shape[1], -1)), -1)
        hidden = self.peak(inputs)
        diff = _subset_formula_differences(forms[:, :, None] - forms[:, None, :])
        both = assigned[:, :, None] & assigned[:, None, :]
        bias = self.pair(self.form(diff.clamp_max(254))) * both[..., None]
        bias = bias.permute(0, 3, 1, 2).contiguous().masked_fill(types[:, None, None] == 0, -torch.inf)
        for i, layer in enumerate(self.layers):
            hidden = layer(hidden, bias, self.ffns[i % len(self.ffns)])
        valid = types >= 2
        gates = self.frag_gate(hidden).squeeze(-1).float() + intensity.clamp_min(1.e-4).log()
        weights = gates.masked_fill(~valid, -1.e4).softmax(-1) * valid
        frag = (weights[..., None] * hidden.float()).sum(1)
        return self.pool_norm(hidden[:, 0].float() + .5 * frag)

    def encode_spectra_hidden(self, batch, *, return_weights=False):
        mask = batch["scan_mask"].bool()
        if mask.ndim != 2 or not 1 <= mask.shape[1] <= NS or not mask.any(-1).all():
            raise ValueError("Expected at least one valid acquisition per molecule")
        # Gather once so masked scans never enter an attention layer.
        keep = mask.flatten().nonzero().flatten()
        scans = {k: batch[k].flatten(0, 1).index_select(0, keep) for k in FIELDS}
        if not (scans["peak_types"][:, 0] == 1).all():
            raise ValueError("Each valid scan needs a root token")
        h = self.encode_scans(scans)
        pooled = h.new_zeros(mask.numel(), h.shape[-1]).index_copy(0, keep, h).view(*mask.shape, -1)
        logits = self.scan_gate(pooled).squeeze(-1).float().masked_fill(~mask, -torch.inf)
        weights = logits.softmax(-1)
        fused = (pooled.float() * weights[..., None]).sum(1)
        return (fused, weights) if return_weights else fused

    def encode_mols(self, m4, v1, elem):
        x = torch.cat([m4.float(), v1.float(), elem.float().clamp_min(0).log1p()], -1)
        return F.normalize(self.mol(x).float(), dim=-1)

    def forward(self, batch):
        h, weights = self.encode_spectra_hidden(batch, return_weights=True)
        x = self.readout(h)
        return dict(m4_logits=self.m4k(x).float(), v1_logits=self.fpv1(x).float(),
                    spec=F.normalize(self.spec(h).float(), dim=-1), scan_weights=weights)


def dequant_q8(value):
    if not isinstance(value, dict) or value.get("__q8__") is not True:
        raise ValueError("Expected a symmetric Q8 matrix")
    q, s = value["q"], value["s"]
    if (q.dtype != torch.int8 or q.ndim != 2 or s.dtype != torch.float16
            or s.shape != (q.shape[0],) or not torch.isfinite(s).all()
            or not (s > 0).all() or (q == -128).any()):
        raise ValueError("Invalid Q8 values or row scales")
    return q.float() * s.float()[:, None]


def load_fold(path, device="cpu", fold=None):
    """Load one verified export. The benchmark checks the live exclusion roster separately."""
    if Path(path).stat().st_size > MAX_BYTES:
        raise ValueError("Q8 checkpoint exceeds the fold budget")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    meta = ck["meta"]
    if (ck.get("model") != RUN or ck.get("format") != "q8" or ck["fold"] not in range(5)
            or meta["fold"] != ck["fold"] or (fold is not None and ck["fold"] != fold)
            or not MIN_COS <= ck["min_cos"] <= 1.):
        raise ValueError("Unexpected model, fold or quantization verification")
    cfg = Config(**ck["cfg"])
    with torch.random.fork_rng(devices=[]):
        model = MISTXXL(cfg)
    state = ck["state_dict"]
    if state.keys() != model.state_dict().keys():
        raise ValueError("Unexpected Q8 state keys")
    tensors = {}
    for name, expected in model.state_dict().items():
        value = state[name]
        if expected.ndim == 2:
            tensor = dequant_q8(value)
        elif torch.is_tensor(value) and value.is_floating_point():
            tensor = value.float()
        else:
            raise ValueError(f"Invalid Q8 parameter {name}")
        if tensor.shape != expected.shape or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid state for {name}")
        tensors[name] = tensor
    model.load_state_dict(tensors, strict=True)
    priors = []
    for k, n in (("q_m4k", M4K_DIM), ("q_v1", FP_V1_DIM)):
        prior = ck[k].float()
        if prior.shape != (n,) or not ((prior > 0) & (prior < 1)).all():
            raise ValueError(f"Invalid {k} in fold {fold}")
        priors.append(prior.to(device))
    return model.eval().to(device), *priors, meta


def load_folds(paths, device="cpu"):
    paths = list(paths)
    if len(paths) != 5:
        raise ValueError("Expected five paths in fold order 0 through 4")
    models = [load_fold(p, device, i) for i, p in enumerate(paths)]
    if any(model.cfg != models[0][0].cfg for model, *_ in models):
        raise ValueError("Inconsistent MIST model configurations")
    return models


@lru_cache(maxsize=8)
def bit_luts(device):
    return _make_bit_lut("little", device), _make_bit_lut("big", device)


def unpack_targets(m4, v1):
    m, v = bit_luts(m4.device)
    return m[m4.long()].flatten(-2), v[v1.long()].flatten(-2)[..., :FP_V1_DIM]


def ensemble(components, in_db):
    """The V6/MIST15 DB normalization operates after averaging raw fold scores."""
    out = np.zeros(len(in_db), dtype=np.float64)
    for raw, weight in zip(components, (.40, .35, .25)):
        ref = raw[in_db & np.isfinite(raw)]
        if len(ref) >= 2 and ref.std() > 1.e-6:
            out += weight * np.clip((raw - ref.mean()) / ref.std(), -4.5, 4.5)
    return np.where(np.isfinite(components).all(0), out, np.nan).astype(np.float32)


def prepare_queries(queries):
    """Tokenize once per query/formula. Keep output row addresses for duplicates."""
    masks, groups = [], []
    for i, query in enumerate(queries):
        smiles = query["smis"]
        db = np.asarray(query.get("in_db", np.ones(len(smiles), bool)), dtype=bool)
        if db.shape != (len(smiles),):
            raise ValueError("in_db must align with candidate SMILES")
        masks.append(db)
        by_formula = {}
        for j, smi in enumerate(smiles):
            target = packed_targets(smi)
            if target is not None:
                by_formula.setdefault(target[2], []).append((j, target))
        for formula, rows in by_formula.items():
            tokens = tokenize_scans(query["specs"], formula)
            if tokens is not None:
                for start in range(0, len(rows), 1024):
                    groups.append((i, tokens, rows[start:start + 1024]))
    batches = []
    while groups:
        group, n = [], 0
        while groups and len(group) < 24 and n + len(groups[-1][2]) <= 1024:
            group.append(groups.pop())
            n += len(group[-1][2])
        scans = collate_scans([x[1] for x in group])
        output_rows, owner, mols = zip(*[
            ((idx, j), k, target) for k, (idx, _, rows) in enumerate(group) for j, target in rows
        ])
        mol_batch = [torch.from_numpy(np.stack([t[k] for t in mols])) for k in (0, 1, 3)]
        batches.append((scans, mol_batch, torch.tensor(owner), output_rows))
    return masks, batches


def _pb(bits, logits, prior, owner):
    p = logits.float().sigmoid().clamp(1.e-5, 1. - 1.e-5)
    offset = torch.log1p(-p) - torch.log1p(-prior)
    weights = p.log() - prior.log() - offset
    return (bits * weights[owner]).sum(-1) + offset.sum(-1)[owner]


@torch.inference_mode()
def score_prepared(prepared, folds, *, fp16=None, embedding_cache=None):
    if not folds:
        raise ValueError("No folds provided")
    device = folds[0][1].device
    mixed = device.type == "cuda" if fp16 is None else fp16
    masks, batches = prepared
    results = [np.full((3, len(mask)), np.nan, np.float64) for mask in masks]
    for batch_id, (cpu_scans, mol_batch, owner, output_rows) in enumerate(batches):
        scans = {k: t.to(device) for k, t in cpu_scans.items()}
        m, v, elem = (t.to(device) for t in mol_batch)
        m, v = unpack_targets(m, v)
        owner = owner.to(device)
        scores = []
        for fold_id, (model, qm, qv, _) in enumerate(folds):
            if model.training:
                raise ValueError("Scoring requires eval mode")
            with torch.autocast(device.type, dtype=torch.float16, enabled=mixed):
                pred = model(scans)
                key = (batch_id, fold_id)
                if embedding_cache is not None and key in embedding_cache:
                    embeddings = embedding_cache[key]
                else:
                    embeddings = model.encode_mols(m, v, elem)
                    if embedding_cache is not None:
                        embedding_cache[key] = embeddings
            # Likelihood sums, normalization and dot products stay in FP32 on T4.
            scores.append(torch.stack((
                _pb(m, pred["m4_logits"], qm, owner),
                _pb(v, pred["v1_logits"], qv, owner),
                (embeddings * pred["spec"][owner]).sum(-1),
            )))
        raw = torch.stack(scores).cpu().numpy().mean(0, dtype=np.float64)
        if not np.isfinite(raw).all():
            raise FloatingPointError("Non-finite MIST score")
        for ii, (i, j) in enumerate(output_rows):
            results[i][:, j] = raw[:, ii]
    return [dict(m19_ens=ensemble(raw, mask), m19_m4k_pb=raw[0].astype(np.float32),
                 m19_v1_pb=raw[1].astype(np.float32), m19_clip=raw[2].astype(np.float32))
            for raw, mask in zip(results, masks)]


def score_queries(queries, folds, *, fp16=None):
    """Each query supplies specs, smis and an optional in_db mask. Invalid rows get NaN."""
    return score_prepared(prepare_queries(queries), folds, fp16=fp16)


def score_v19_mist_xxl(queries, paths, device="cpu", *, fp16=None,
                       mist_tta_inst_ids: tuple[int, ...] = (2, 3),
                       extra_inst_ids=(), instrument_scores=None):
    """Average per-instrument ensembles after DB normalization, as in WS57.

    A single call owns the cache, so neither model states nor candidate order
    can change beneath it. Extra instruments supply fitted meta columns only.
    """
    ids = tuple(mist_tta_inst_ids)
    if (len(ids) != len(set(ids)) or
            any(type(i) is not int or i not in (1, 2, 3) for i in (*ids, *extra_inst_ids))):
        raise ValueError("Invalid MIST TTA instrument IDs")
    prepared = prepare_queries(queries)
    folds = load_folds(paths, device)
    passes = ids or (None,)
    cache, results = {}, {}
    for iid in dict.fromkeys((*passes, *extra_inst_ids)):
        if iid is not None:
            for scans, *_ in prepared[1]:
                scans["inst_id"] = scans["scan_mask"].long() * iid
        rows = score_prepared(prepared, folds, fp16=fp16, embedding_cache=cache)
        results[iid] = rows
        if instrument_scores is not None:
            instrument_scores[iid] = [row["m19_ens"] for row in rows]
    if len(passes) == 1:
        return results[passes[0]]
    return [{k: np.mean([row[k] for row in group], axis=0, dtype=np.float64)
             for k in group[0]} for group in zip(*(results[i] for i in passes), strict=True)]

