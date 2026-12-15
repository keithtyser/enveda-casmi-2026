"""Peaks with their offset from the precursor written beside them (S231; Astra's first representation change, 2026-11-13).

A spectrum-first row (casmi.spectrum_likelihood.encode3) gives a peak as three tokens: whole m/z, thousandths, intensity
bucket. Every number is a pair of independent learned tokens, so to see that a peak is 18.011 below the precursor the
model has to learn subtraction. An offset row adds that difference after every peak, in the same number tokens:

    BOS SEP UNK UNK <precursor> <adduct> <instrument> <energy> PK O F F <peak> <offset> <peak> <offset> ... SEP <mass> <structure> EOS
    <peak>   := <whole m/z> <thousandths> <intensity bucket>                 (unchanged)
    <offset> := ['-'] <whole> <thousandths>      precursor m/z minus peak m/z, in thousandths as the tokens carry them;
                                                  '-' when the peak lies above the precursor; UNK UNK without a precursor

Nothing is removed: every peak triple is there in its place, and dropping the marker and the offsets gives the row back
token for token (`without_offsets`). The offset is the difference of two m/z values. It is a neutral loss only when the
fragment keeps the precursor's charge carrier and charge; nothing here says so. A row that would not fit the context
with its offsets is not written this way (it stays an ordinary row): no peak is dropped to make room.
"""
import numpy as np

from casmi import joint_rows
from casmi import spectrum_likelihood as sl

MARKER = 'OFF'
_MARK = [sl.BYTE0 + ord(c) - 32 for c in MARKER]
MINUS = sl.BYTE0 + ord('-') - 32


def _thousandths(whole, milli):
    return (int(whole) - sl.WHOLE0) * 1000 + int(milli) - sl.MILLI0


def with_offsets(tokens, start, *, context=654, room=0):
    """(tokens, start) of the row or prefix with an offset after every peak, or None when it would not fit `context`
    with `room` tokens to spare (a prefix that a structure is still to be written after)."""
    head, peaks, tail = joint_rows.split(tokens, start)
    known = head[4] != sl.UNK and head[5] != sl.UNK
    precursor = _thousandths(head[4], head[5]) if known else None
    out = list(head) + _MARK
    for whole, milli, intensity in peaks.tolist():
        out += [whole, milli, intensity]
        if precursor is None:
            out += [sl.UNK, sl.UNK]
            continue
        d = precursor - _thousandths(whole, milli)
        out += ([MINUS] if d < 0 else []) + [sl.WHOLE0 + abs(d) // 1000, sl.MILLI0 + abs(d) % 1000]
    if len(out) + len(tail) + room > context:
        return None
    out = np.asarray(out + list(tail), np.asarray(tokens).dtype)
    return out, len(out) - len(tail) + 3


def without_offsets(tokens, start):
    """The ordinary row of an offset row: (tokens, start). Raises ValueError when the row is not an offset row or an
    offset is not the difference its peak and precursor give."""
    tokens = [int(t) for t in tokens]
    head, at, end = tokens[:joint_rows.HEAD], joint_rows.HEAD + len(_MARK), start - 3
    if tokens[0] != sl.BOS or head[-1] != sl.PK or tokens[joint_rows.HEAD:at] != _MARK or tokens[end] != sl.SEP:
        raise ValueError('not an offset row')
    known = head[4] != sl.UNK and head[5] != sl.UNK
    precursor = _thousandths(head[4], head[5]) if known else None
    peaks = []
    while at < end:
        whole, milli, intensity = tokens[at:at + 3]
        at += 3
        negative = tokens[at] == MINUS
        at += negative
        pair, at = tokens[at:at + 2], at + 2
        if precursor is None:
            ok = pair == [sl.UNK, sl.UNK] and not negative
        else:
            d = precursor - _thousandths(whole, milli)
            ok = (d < 0) == negative and pair == [sl.WHOLE0 + abs(d) // 1000, sl.MILLI0 + abs(d) % 1000]
        if not ok or at > end:
            raise ValueError('an offset does not match its peak')
        peaks += [whole, milli, intensity]
    out = np.asarray(head + peaks + tokens[end:], np.asarray(tokens).dtype if isinstance(tokens, np.ndarray) else np.int64)
    return out, len(head) + len(peaks) + 3
