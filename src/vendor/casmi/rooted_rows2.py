"""Scheme-2 rows of the spelling regimes (S255 to S258 under casmi.tokens2, S237).

A scheme-2 writing row is `BOS P2S A{0..3} MASS M FORM <formula> SEP SMILES <structure> EOS` and its scored part
begins after FORM. The marker of a respelled row is written as CHARACTER tokens between the last acquisition block and
MASS; an upper-case letter as a character token never occurs in a structure (the lexer writes atoms as element tokens),
so a marker cannot be mistaken for structure text:

    rooted / bank   BOS P2S A.. H V Y MASS M FORM <formula> SEP SMILES <the SMILES from the rule's atom> EOS
    opening         BOS P2S A.. O P N MASS M FORM <formula> SEP SMILES <first K structure tokens> EOS
    exercise        BOS P2S S P C <input SMILES> [space <element> <ordinal>] MASS M FORM <formula> SEP SMILES
                    <target> [space <target> space <target>] EOS          (from a structure-only row, no acquisition)

The texts, the conventions, the exercises and the identity rule are casmi.rooted_smiles' (scheme 1): only the tokens
differ. An opening is K structure TOKENS here (an atom is one token), not K characters.
"""
import numpy as np

from casmi import rooted_smiles as rs
from casmi import tokens2 as t2

MARKERS = dict(rs.MARKERS, opening='OPN')
SPACE = t2.char(' ')


def mark(text):
    return [t2.char(c) for c in text]


def split(tokens, start):
    """(tokens before MASS, [MASS, mass pair, FORM], formula tokens with SEP and SMILES, structure tokens) of a
    scheme-2 writing row without a marker, or None."""
    tokens = np.asarray(tokens).astype(np.int64)
    if start < 6 or tokens[start - 1] != t2.FORM or tokens[start - 4] != t2.MASS or tokens[-1] != t2.EOS or tokens[1] != t2.P2S:
        return None
    if not (tokens[start - 5] == t2.P2S or t2.WHOLE0 <= tokens[start - 5] < t2.CHARGE0 + t2.CHARGES):          # straight after P2S or after an acquisition block: no marker yet
        return None
    answer = tokens[start:-1]
    seps = np.flatnonzero(answer == t2.SEP)
    if not len(seps) or seps[0] + 1 >= len(answer) or answer[seps[0] + 1] != t2.SMILES:
        return None
    body = answer[seps[0] + 2:]
    if not len(body) or body.min() < t2.CHAR0 or body.max() >= t2.WHOLE0:
        return None
    return tokens[:start - 4].tolist(), tokens[start - 4:start].tolist(), answer[:seps[0] + 2].tolist(), body.tolist()


def smiles_of(tokens, start):
    parts = split(tokens, start)
    return None if parts is None else t2.smiles_text(parts[3])


def _row(before, marker, mass, formula, body, context):
    if len(formula) - 2 + len(body) > t2.MAX_STRUCTURE:
        return None
    out = before + mark(marker) + mass + formula + body + [t2.EOS]
    if len(out) > context:
        return None
    return np.asarray(out, np.int16), len(before) + len(marker) + len(mass)


def rooted_row(tokens, start, rule, *, seed=0, context=t2.CONTEXT, text=None, marker=True):
    """(tokens, start) of the row with its SMILES written under `rule` and the rule's marker before MASS, or None."""
    parts = split(tokens, start)
    if parts is None or rule not in rs.MARKERS:
        return None
    before, mass, formula, body = parts
    text = text or rs.rooted(t2.smiles_text(body), rule, seed)
    spelled = t2.smiles_tokens(text) if text else None
    if spelled is None:
        return None
    return _row(before, rs.MARKERS[rule] if marker else '', mass, formula, spelled, context)


def opening_row(tokens, start, count, *, context=t2.CONTEXT):
    """(tokens, start) of the opening row: the row cut after the first `count` structure tokens, marker OPN."""
    parts = split(tokens, start)
    if parts is None or count < 1:
        return None
    before, mass, formula, body = parts
    return _row(before, MARKERS['opening'], mass, formula, body[:count], context)


def spell_row(tokens, start, kind, *, rule='heavy', seed=0, context=t2.CONTEXT):
    """(tokens, start) of the exercise row (casmi.rooted_smiles.exercise) made from a structure-only row, or None."""
    parts = split(tokens, start)
    if parts is None or parts[0] != [t2.BOS, t2.P2S]:
        return None
    before, mass, formula, body = parts
    made = rs.exercise(t2.smiles_text(body), kind, rule=rule, seed=seed)
    if made is None:
        return None
    given, statement, targets = made
    asked = t2.smiles_tokens(given)
    wanted = [t2.smiles_tokens(t) for t in targets]
    if asked is None or any(w is None for w in wanted):
        return None
    asked = mark(rs.KINDS[kind]) + asked
    if statement is not None:
        if statement[0] not in t2._ELEMENT or statement[1] >= t2.WHOLE:
            return None
        asked += [SPACE, t2._ELEMENT[statement[0]], t2.WHOLE0 + statement[1]]
    answer = [t for k, w in enumerate(wanted) for t in ([SPACE] if k else []) + w]
    if len(formula) - 2 + len(answer) > t2.MAX_STRUCTURE:
        return None
    out = before + asked + mass + formula + answer + [t2.EOS]
    if len(out) > context:
        return None
    return np.asarray(out, np.int16), len(before) + len(asked) + len(mass)


def read_row(tokens, start):
    """(marker text, tokens between the marker and MASS, formula text, structure tokens after SMILES) of a marked row,
    or None when the row has no marker of this module."""
    tokens = np.asarray(tokens).astype(np.int64)
    if tokens[start - 1] != t2.FORM or tokens[start - 4] != t2.MASS or tokens[-1] != t2.EOS:
        return None
    answer = tokens[start:-1].tolist()
    if t2.SEP not in answer:
        return None
    cut = answer.index(t2.SEP)
    formula = t2.formula_text(answer[:cut])
    known = {tuple(mark(m)): m for m in list(MARKERS.values()) + list(rs.KINDS.values())}
    body = tokens[:start - 4].tolist()
    for at in range(2, len(body) - 2):                           # the first three upper-case character tokens in a row
        if tuple(body[at:at + 3]) in known:
            return known[tuple(body[at:at + 3])], body[at + 3:], formula, answer[cut + 2:]
    return None


def read_spell_row(tokens, start):
    """(kind, input text, statement or None, [target texts]) of an exercise row, or None."""
    read = read_row(tokens, start)
    kinds = {v: k for k, v in rs.KINDS.items()}
    if read is None or read[0] not in kinds:
        return None
    _, asked, _, answer = read
    statement = None
    if len(asked) > 3 and t2.WHOLE0 <= asked[-1] < t2.WHOLE0 + t2.WHOLE and asked[-3] == SPACE:
        statement, asked = (t2._STRING[asked[-2]], asked[-1] - t2.WHOLE0), asked[:-3]
    given = t2.smiles_text(asked)
    pieces, piece = [], []
    for t in answer + [SPACE]:
        if t == SPACE:
            pieces.append(t2.smiles_text(piece)); piece = []
        else:
            piece.append(t)
    if given is None or any(p is None for p in pieces):
        return None
    return kinds[read[0]], given, statement, pieces


def mark_prefix(prefix, marker):
    """A reader's writing prefix (casmi.tokens2.p2s_prefix: it ends MASS M FORM) with a marker before MASS."""
    prefix = list(prefix)
    return prefix[:-4] + mark(marker) + prefix[-4:]


def mark_row(row, start, marker):
    """A whole writing row (tokens, start) with a marker before MASS: how a ranking pass scores a text in a mode."""
    row = np.asarray(row)
    return np.concatenate([row[:start - 4], np.asarray(mark(marker), row.dtype), row[start - 4:]]), start + len(marker)
