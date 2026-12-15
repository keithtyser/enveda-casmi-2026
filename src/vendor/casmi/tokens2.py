"""Scheme 2 of the token model: vocabulary, lexer and row grammar (S237; Astra's frozen table, 2026-11-13).

Scheme 1 (casmi.spectrum_likelihood) writes a structure character by character, a mass as whole number plus
thousandths, and tops out at m/z 2,000 and 654 tokens. Scheme 2 is the vocabulary a larger model starts from:

    class             count   ids                 what
    controls             12   0..11               PAD BOS EOS UNK SEP PK S2P P2S ACQ FORM SMILES MASS
    characters           95   12..106             ASCII 32..126: bonds, branches, brackets, signs, digits inside brackets
    element symbols     126   107..232            elements 1..118 by atomic number, then aromatic b c n o p s se as
    ring closures       100   233..332            0..9, then %10..%99
    whole numbers     4,096   333..4428           the whole part of a mass and every count of a formula
    fractions        10,000   4429..14428         ten-thousandths of a mass
    intensity             8   14429..14436        min(7, floor(-log2(relative intensity))), as scheme 1
    collision energy     42   14437..14478        41 steps of 5 eV and unknown, as scheme 1
    adduct               64   14479..14542        index in the pack's adduct vocabulary, 63 unknown, as scheme 1
    instrument           16   14543..14558        the pack's instrument class, 0 unknown, as scheme 1
    polarity              3   14559..14561        positive, negative, unknown
    precursor charge      8   14562..14569        -3 -2 -1 +1 +2 +3, unknown, other
                     14,570

Lexer. A formula is an element token and one whole-number token per element (`C10H15N1`). A SMILES is read atom by
atom: outside brackets `Cl` and `Br` are one token, B C N O P S F I and aromatic b c n o p s one token each, a digit
or `%nn` is a ring-closure token, everything else a character; inside brackets the element is one token (the longest
symbol that is an element: `[Cn]` is copernicium, while `Cn` outside brackets is carbon then aromatic nitrogen), `H`
is the hydrogen token, and isotope, hydrogen count, charge and class are characters. No letter is ever a character
token in a structure, so a text has exactly one token sequence; `smiles_text` gives the text back, and a sequence that
spells an element or a ring closure with characters is not canonical (`canonical`): `written_text` refuses it.

Masses. M(x) = W[q // 10000] F[q % 10000] with q = round(10000 x); a missing mass is UNK UNK; a mass outside
0 <= x < 4096 is refused (None), never clipped.

Rows (start = the first scored position):

    A   := ACQ M(precursor) <adduct> <instrument> <energy> <polarity> <charge> PK (W F <intensity>){1..128}
    S2P := BOS S2P FORM <formula> SEP SMILES <structure> SEP MASS M(exact mass of the structure) A EOS
           scored: the peak triples and EOS (the ranking direction)
    P2S := BOS P2S A{0..3} MASS M(measured neutral mass) FORM <formula> SEP SMILES <structure> EOS
           scored: from the formula on (the writer); no A: a structure without a spectrum

The measured neutral mass comes from precursor and adduct alone (casmi.spectrum_likelihood.measured_mass). Peaks are
merged only when equal to the ten-thousandth, kept above 0.005 of the base peak, the 128 strongest, in ascending m/z.
"""
import math
import re

import numpy as np

from casmi import peak_curation
from casmi import spectrum_likelihood as sl

PAD, BOS, EOS, UNK, SEP, PK, S2P, P2S, ACQ, FORM, SMILES, MASS = range(12)
CONTROLS = 12
CHAR0, CHARS = CONTROLS, 95
SYMBOLS = ('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe '
           'Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr '
           'Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og').split()
AROMATIC = ('b', 'c', 'n', 'o', 'p', 's', 'se', 'as')
ELEMENT0, ELEMENTS = CHAR0 + CHARS, len(SYMBOLS) + len(AROMATIC)
RING0, RINGS = ELEMENT0 + ELEMENTS, 100
WHOLE0, WHOLE = RING0 + RINGS, 4096
FRAC0, FRAC = WHOLE0 + WHOLE, 10000
INTENSITY0, INTENSITY = FRAC0 + FRAC, 8
ENERGY0, ENERGY = INTENSITY0 + INTENSITY, 42
ADDUCT0, ADDUCTS = ENERGY0 + ENERGY, 64
INSTRUMENT0, INSTRUMENTS = ADDUCT0 + ADDUCTS, 16
POLARITY0, POLARITIES = INSTRUMENT0 + INSTRUMENTS, 3
CHARGE0, CHARGES = POLARITY0 + POLARITIES, 8
VOCAB = CHARGE0 + CHARGES
assert len(SYMBOLS) == 118 and ELEMENTS == 126 and VOCAB == 14570

ENERGY_UNKNOWN, ADDUCT_UNKNOWN, INSTRUMENT_UNKNOWN = ENERGY0 + ENERGY - 1, ADDUCT0 + ADDUCTS - 1, INSTRUMENT0
POSITIVE, NEGATIVE, POLARITY_UNKNOWN = POLARITY0, POLARITY0 + 1, POLARITY0 + 2
CHARGE_UNKNOWN, CHARGE_OTHER = CHARGE0 + 6, CHARGE0 + 7
MAX_PEAKS, FLOOR, MAX_STRUCTURE, CONTEXT, MAX_ACQUISITIONS = 128, .005, 512, 2048, 3
ROLES = 5                                                        # other, count, precursor mass, fragment m/z, neutral or candidate mass
ROLE_OTHER, ROLE_COUNT, ROLE_PRECURSOR, ROLE_FRAGMENT, ROLE_MASS = range(ROLES)

_ELEMENT = {s: ELEMENT0 + i for i, s in enumerate(SYMBOLS)}
_AROMATIC = {s: ELEMENT0 + len(SYMBOLS) + i for i, s in enumerate(AROMATIC)}
_STRING = ([None] * CONTROLS + [chr(32 + i) for i in range(CHARS)] + list(SYMBOLS) + list(AROMATIC)
           + [str(i) for i in range(10)] + [f'%{i}' for i in range(10, 100)])
_ORGANIC = frozenset('BCNOPSFI')
_FORMULA = re.compile(r'(?:[A-Z][a-z]?\d+)+')
_COUNT = re.compile(r'([A-Z][a-z]?)(\d+)')
_ISOTOPE = {}


def char(c):
    return CHAR0 + ord(c) - 32


def formula_tokens(formula):
    """Tokens of a formula with every count written ('C10H15N1'): an element token and a whole-number token per element.
    None when it is not such a formula, names no element, or a count does not fit a whole-number token."""
    if not isinstance(formula, str) or not _FORMULA.fullmatch(formula):
        return None
    out = []
    for symbol, count in _COUNT.findall(formula):
        if symbol not in _ELEMENT or int(count) >= WHOLE:
            return None
        out += [_ELEMENT[symbol], WHOLE0 + int(count)]
    return out


def smiles_tokens(smiles):
    """Tokens of a SMILES, atom by atom (see the module text). None for text this lexer does not write: a letter that is
    no atom where an atom must stand, a `%` without two digits, an unclosed bracket, a character outside ASCII 32..126."""
    out, i, n, inside = [], 0, len(smiles), False
    while i < n:
        c = smiles[i]
        if not 32 <= ord(c) <= 126:
            return None
        if inside:
            if c == ']':
                inside = False
                out.append(char(c)); i += 1
            elif c.isupper():
                two = smiles[i:i + 2]
                if len(two) == 2 and two[1].islower() and two in _ELEMENT:
                    out.append(_ELEMENT[two]); i += 2
                elif c in _ELEMENT:
                    out.append(_ELEMENT[c]); i += 1
                else:
                    return None
            elif c.islower():
                two = smiles[i:i + 2]
                if two in ('se', 'as'):
                    out.append(_AROMATIC[two]); i += 2
                elif c in _AROMATIC:
                    out.append(_AROMATIC[c]); i += 1
                else:
                    return None
            else:
                out.append(char(c)); i += 1
        elif c == '[':
            inside = True
            out.append(char(c)); i += 1
        elif c == '%':
            digits = smiles[i + 1:i + 3]
            if len(digits) != 2 or not digits.isdigit() or int(digits) < 10:
                return None
            out.append(RING0 + int(digits)); i += 3
        elif c.isdigit():
            out.append(RING0 + int(c)); i += 1
        elif c.isupper():
            two = smiles[i:i + 2]
            if two in ('Cl', 'Br'):
                out.append(_ELEMENT[two]); i += 2
            elif c in _ORGANIC:
                out.append(_ELEMENT[c]); i += 1
            else:
                return None
        elif c.islower():
            if c not in _AROMATIC:
                return None
            out.append(_AROMATIC[c]); i += 1
        else:
            out.append(char(c)); i += 1
    return None if inside or not out else out


def smiles_text(tokens):
    """The text of structure tokens (characters, elements, ring closures), whatever their order; None when another
    token is among them. Not a check that the tokens are what the lexer writes for that text: see `canonical`."""
    out = []
    for t in tokens:
        t = int(t)
        if not CHAR0 <= t < WHOLE0:
            return None
        out.append(_STRING[t])
    return ''.join(out)


def canonical(tokens):
    """True when structure tokens are exactly what `smiles_tokens` writes for their text. [C, l] as two tokens spells
    'Cl' but is not canonical; neither is a digit written as a character outside brackets."""
    text = smiles_text(tokens)
    return text is not None and smiles_tokens(text) == [int(t) for t in tokens]


def formula_text(tokens):
    """'C10H15N1' of formula tokens (element, whole number)+, or None."""
    tokens = [int(t) for t in tokens]
    if not tokens or len(tokens) % 2:
        return None
    out = []
    for symbol, count in zip(tokens[0::2], tokens[1::2]):
        if not ELEMENT0 <= symbol < ELEMENT0 + len(SYMBOLS) or not WHOLE0 <= count < WHOLE0 + WHOLE:
            return None
        out.append(f'{_STRING[symbol]}{count - WHOLE0}')
    return ''.join(out)


def structure_tokens(text):
    """(formula tokens, structure tokens) of 'formula|SMILES', or None when either cannot be written or the two
    together exceed MAX_STRUCTURE tokens."""
    formula, bar, smiles = text.partition('|') if isinstance(text, str) else ('', '', '')
    if not bar or '|' in smiles:
        return None
    head, body = formula_tokens(formula), smiles_tokens(smiles)
    if head is None or body is None or len(head) + len(body) > MAX_STRUCTURE:
        return None
    return head, body


def written_text(tokens):
    """'formula|SMILES' of what the writer wrote after FORM (<formula> SEP SMILES <structure>, EOS already removed), or
    None when it is not that grammar or the structure tokens are not canonical (an element spelled with characters is
    refused here, so one text is never counted under two token sequences)."""
    tokens = [int(t) for t in tokens]
    if SEP not in tokens:
        return None
    at = tokens.index(SEP)
    if at + 1 >= len(tokens) or tokens[at + 1] != SMILES:
        return None
    formula, body = formula_text(tokens[:at]), tokens[at + 2:]
    if formula is None or not body or not canonical(body):
        return None
    return formula + '|' + smiles_text(body)


def mass_pair(value):
    """[W, F] of a mass to the ten-thousandth; [UNK, UNK] for a missing one (None or NaN); None when it lies outside
    0 <= value < 4096 (refused, not clipped)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return [UNK, UNK]
    if not math.isfinite(float(value)):
        return None
    q = int(round(float(value) * 10000.))
    if not 0 <= q < WHOLE * 10000:
        return None
    return [WHOLE0 + q // 10000, FRAC0 + q % 10000]


def pair_value(whole, fraction):
    """The mass of a (W, F) pair, None for UNK UNK. Raises ValueError for anything else."""
    whole, fraction = int(whole), int(fraction)
    if whole == UNK and fraction == UNK:
        return None
    if not (WHOLE0 <= whole < WHOLE0 + WHOLE and FRAC0 <= fraction < FRAC0 + FRAC):
        raise ValueError('not a mass pair')
    return ((whole - WHOLE0) * 10000 + fraction - FRAC0) / 10000.


def formula_mass(formula):
    """Monoisotopic mass of a formula text from the most common isotope of each element (RDKit's table). For a neutral,
    unlabelled structure this is its exact mass; for an ion it is off by the electrons of its charge (0.00055 Da each),
    so rows take a structure's mass from the structure (casmi.spectrum_likelihood.neutral_mass_of), not from here."""
    if not _ISOTOPE:
        from rdkit import Chem
        table = Chem.GetPeriodicTable()
        _ISOTOPE.update({s: table.GetMostCommonIsotopeMass(s) for s in SYMBOLS})
    return sum(_ISOTOPE[symbol] * int(count) for symbol, count in _COUNT.findall(formula))


def peak_tokens(mz, intensity, *, max_peaks=MAX_PEAKS, floor=FLOOR, curate=None, precursor=None):
    """(tokens, peaks outside 0 < m/z < 4096): three tokens a peak (W, F, intensity bucket) in ascending m/z. Points equal
    to the ten-thousandth are summed; peaks under `floor` of the base peak are left out; of more than `max_peaks` the
    strongest are kept (scheme 1's rules at the finer unit). A peak outside the range is not written and is counted, so
    the caller can refuse the row."""
    mz, intensity = np.asarray(mz, np.float64), np.asarray(intensity, np.float64)
    ok = np.isfinite(mz) & np.isfinite(intensity) & (intensity > 0) & (mz > 0)
    key = np.round(mz[ok] * 10000.).astype(np.int64)
    weight = intensity[ok]
    inside = key < WHOLE * 10000
    outside = int((~inside).sum())
    key, weight = key[inside], weight[inside]
    if not len(key):
        return [], outside
    keys, inverse = np.unique(key, return_inverse=True)
    summed = np.bincount(inverse, weights=weight)
    if curate is not None:                                # casmi.peak_curation (S269) with the acquisition's precursor m/z
        pick = peak_curation.select(keys / 10000., summed, curation=curate, floor=floor, max_peaks=max_peaks, precursor=precursor)
        keys, summed = keys[pick], summed[pick]
        if not len(keys):
            return [], outside
        top = summed.max()
    else:
        top = summed.max()
        keep = summed >= floor * top
        keys, summed = keys[keep], summed[keep]
        if len(keys) > max_peaks:
            tallest = np.sort(np.argsort(-summed, kind='stable')[:max_peaks])
            keys, summed = keys[tallest], summed[tallest]
    bucket = np.minimum(INTENSITY - 1, np.floor(-np.log2(summed / top) + 1e-12).astype(np.int64))
    out = np.empty(3 * len(keys), np.int64)
    out[0::3], out[1::3], out[2::3] = WHOLE0 + keys // 10000, FRAC0 + keys % 10000, INTENSITY0 + bucket
    return out.tolist(), outside


def energy_token(energy):
    return ENERGY0 + sl.energy_token(energy) - sl.ENERGY0        # scheme 1's steps


def polarity_token(mode):
    """The pack's and the query loader's ionisation mode: 1 positive, 2 negative, anything else unknown."""
    return POSITIVE if mode == 1 else NEGATIVE if mode == 2 else POLARITY_UNKNOWN


def charge_token(adduct):
    """The precursor's charge from the adduct's name ('[M+2H]2+' -> +2, '[M-H]-' -> -1): one of -3..-1, +1..+3; other for
    a larger charge; unknown when the name does not end in a charge ('OTHER', None)."""
    match = re.search(r'\](\d*)([+-])$', adduct) if isinstance(adduct, str) else None
    if not match:
        return CHARGE_UNKNOWN
    size = int(match[1] or 1)
    if not 1 <= size <= 3:
        return CHARGE_OTHER
    return CHARGE0 + (3 - size if match[2] == '-' else 2 + size)


def acquisition(precursor, adduct, instrument, energy, mode, adduct_name, mz, intensity, *, max_peaks=MAX_PEAKS, floor=FLOOR):
    """One acquisition block A, or None: no peak survives, a peak or the precursor lies outside the mass range. adduct:
    index in the pack's vocabulary (None or out of 0..62: unknown); adduct_name: its text, for the charge; a missing
    precursor (None, NaN) is UNK UNK."""
    peaks, outside = peak_tokens(mz, intensity, max_peaks=max_peaks, floor=floor)
    pair = mass_pair(None if precursor is None else float(precursor))
    if not peaks or outside or pair is None:
        return None
    adduct = ADDUCT_UNKNOWN if adduct is None or not 0 <= int(adduct) < ADDUCTS - 1 else ADDUCT0 + int(adduct)
    instrument = INSTRUMENT_UNKNOWN if instrument is None or not 0 <= int(instrument) < INSTRUMENTS else INSTRUMENT0 + int(instrument)
    return [ACQ] + pair + [adduct, instrument, energy_token(energy), polarity_token(mode), charge_token(adduct_name), PK] + peaks


def s2p_row(text, block, mass=None):
    """(tokens, start) of the ranking row for a structure text 'formula|SMILES' and one acquisition block; text None for
    a spectrum without a structure (FORM SEP SMILES SEP MASS UNK UNK). mass: the structure's exact mass when the caller
    has it; otherwise it is computed from the structure (RDKit's exact mass, electrons of a charge included). None when
    the structure or its mass cannot be written."""
    if block is None:
        return None
    if text is None:
        head = [BOS, S2P, FORM, SEP, SMILES, SEP, MASS, UNK, UNK]
    else:
        made = structure_tokens(text)
        if made is not None and mass is None:
            mass = sl.neutral_mass_of(text)
        pair = mass_pair(mass) if made and mass is not None else None
        if made is None or pair is None:
            return None
        head = [BOS, S2P, FORM] + made[0] + [SEP, SMILES] + made[1] + [SEP, MASS] + pair
    row = head + list(block) + [EOS]
    return np.asarray(row, np.int16), len(head) + list(block).index(PK) + 1


def p2s_prefix(blocks, measured):
    """Tokens of a writing row up to and including FORM: BOS P2S A{0..3} MASS M(measured). None when the mass is out of
    range or there are more than three blocks."""
    pair = mass_pair(measured)
    if pair is None or len(blocks) > MAX_ACQUISITIONS or any(b is None for b in blocks):
        return None
    return [BOS, P2S] + [t for b in blocks for t in b] + [MASS] + pair + [FORM]


def p2s_row(text, blocks, measured):
    """(tokens, start) of the writing row: the structure text after zero to three acquisition blocks. None when the
    structure or the mass cannot be written."""
    made, prefix = structure_tokens(text), p2s_prefix(blocks, measured)
    if made is None or prefix is None:
        return None
    return np.asarray(prefix + made[0] + [SEP, SMILES] + made[1] + [EOS], np.int16), len(prefix)


def _block(tokens, at):
    """(fields of the acquisition block that starts at `at`, index after it)."""
    if tokens[at] != ACQ or tokens[at + 8] != PK:
        raise ValueError('not an acquisition block')
    adduct, instrument, energy, polarity, charge = tokens[at + 3:at + 8]
    if not (ADDUCT0 <= adduct < ADDUCT0 + ADDUCTS and INSTRUMENT0 <= instrument < INSTRUMENT0 + INSTRUMENTS and ENERGY0 <= energy < ENERGY0 + ENERGY
            and POLARITY0 <= polarity < POLARITY0 + POLARITIES and CHARGE0 <= charge < CHARGE0 + CHARGES):
        raise ValueError('acquisition labels out of place')
    peaks, i = [], at + 9
    while i + 2 < len(tokens) and WHOLE0 <= tokens[i] < WHOLE0 + WHOLE:
        if not INTENSITY0 <= tokens[i + 2] < INTENSITY0 + INTENSITY:
            raise ValueError('a peak is not three tokens')
        peaks.append((pair_value(tokens[i], tokens[i + 1]), tokens[i + 2] - INTENSITY0))
        i += 3
    if not peaks:
        raise ValueError('an acquisition without peaks')
    return dict(precursor=pair_value(tokens[at + 1], tokens[at + 2]), adduct=adduct - ADDUCT0, instrument=instrument - INSTRUMENT0, energy=energy - ENERGY0,
                polarity=polarity - POLARITY0, charge=charge - CHARGE0, peaks=peaks), i


def fields(tokens):
    """What a scheme-2 row says: dict(direction 'S2P' or 'P2S', text 'formula|SMILES' or None, mass, acquisitions).
    Raises ValueError for anything that is not a whole row of this grammar (a scheme-1 row among them)."""
    tokens = [int(t) for t in tokens]
    if len(tokens) < 4 or tokens[0] != BOS or tokens[1] not in (S2P, P2S) or tokens[-1] != EOS:
        raise ValueError('not a scheme-2 row')

    def structure(at):                                           # FORM <formula> SEP SMILES <structure>, ended by SEP or EOS
        if tokens[at] != FORM:
            raise ValueError('FORM expected')
        end = tokens.index(SEP, at)
        if tokens[end + 1] != SMILES:
            raise ValueError('SMILES expected')
        stop = end + 2
        while CHAR0 <= tokens[stop] < WHOLE0:
            stop += 1
        if stop == end + 2 and end == at + 1:
            return None, stop                                    # no structure
        text = written_text(tokens[at + 1:stop])
        if text is None:
            raise ValueError('the structure is not canonical tokens')
        return text, stop

    if tokens[1] == S2P:
        text, at = structure(2)
        if tokens[at] != SEP or tokens[at + 1] != MASS:
            raise ValueError('MASS expected')
        mass = pair_value(tokens[at + 2], tokens[at + 3])
        block, at = _block(tokens, at + 4)
        if at != len(tokens) - 1:
            raise ValueError('tokens after the peaks')
        return dict(direction='S2P', text=text, mass=mass, acquisitions=[block])
    blocks, at = [], 2
    while tokens[at] == ACQ:
        block, at = _block(tokens, at)
        blocks.append(block)
    if tokens[at] != MASS or len(blocks) > MAX_ACQUISITIONS:
        raise ValueError('MASS expected')
    mass = pair_value(tokens[at + 1], tokens[at + 2])
    text, at = structure(at + 3)
    if at != len(tokens) - 1 or text is None:
        raise ValueError('tokens after the structure')
    return dict(direction='P2S', text=text, mass=mass, acquisitions=blocks)


def roles(tokens):
    """The role of every token for the field-role embeddings (a torch tensor of ids, any shape ending in the row): a
    whole-number or fraction token is a count (after an element), a precursor mass (after ACQ), a neutral or candidate
    mass (after MASS) or a fragment m/z (anything else); every other token is ROLE_OTHER. A token's role depends only on
    the tokens before it."""
    import torch
    before = torch.nn.functional.pad(tokens, (1, 0), value=PAD)[..., :-1]
    twice = torch.nn.functional.pad(tokens, (2, 0), value=PAD)[..., :-2]
    whole = (tokens >= WHOLE0) & (tokens < WHOLE0 + WHOLE)
    fraction = (tokens >= FRAC0) & (tokens < FRAC0 + FRAC)
    lead = torch.where(whole, before, twice)                     # the token before the pair
    kind = torch.full_like(tokens, ROLE_FRAGMENT)
    kind = torch.where(lead == ACQ, torch.full_like(kind, ROLE_PRECURSOR), kind)
    kind = torch.where(lead == MASS, torch.full_like(kind, ROLE_MASS), kind)
    kind = torch.where(whole & (before >= ELEMENT0) & (before < ELEMENT0 + ELEMENTS), torch.full_like(kind, ROLE_COUNT), kind)
    return torch.where(whole | fraction, kind, torch.zeros_like(kind))


def written_roles(token):
    """Roles of tokens the writer has just written: after FORM a whole number is always a count."""
    import torch
    return torch.where((token >= WHOLE0) & (token < WHOLE0 + WHOLE), torch.full_like(token, ROLE_COUNT), torch.zeros_like(token))


def drop_labels(x, *, instrument=0., energy=0., adduct=0., generator=None):
    """Training rows with labels dropped at random, by token class (scheme 1 did it by column): each instrument token
    becomes unknown with chance `instrument`, each energy token with `energy`, each adduct token with `adduct`; with the
    adduct the charge after it becomes unknown too (it is read off the adduct). Polarity is never dropped."""
    import torch
    out = x
    draw = lambda: torch.rand(x.shape, device=x.device, generator=generator)
    if instrument:
        out = torch.where((x >= INSTRUMENT0) & (x < INSTRUMENT0 + INSTRUMENTS) & (draw() < instrument), torch.full_like(x, INSTRUMENT_UNKNOWN), out)
    if energy:
        out = torch.where((x >= ENERGY0) & (x < ENERGY0 + ENERGY) & (draw() < energy), torch.full_like(x, ENERGY_UNKNOWN), out)
    if adduct:
        hit = (x >= ADDUCT0) & (x < ADDUCT0 + ADDUCTS) & (draw() < adduct)
        out = torch.where(hit, torch.full_like(x, ADDUCT_UNKNOWN), out)
        after = torch.nn.functional.pad(hit, (4, 0))[..., :-4]   # adduct, instrument, energy, polarity, charge
        out = torch.where(after & (x >= CHARGE0) & (x < CHARGE0 + CHARGES), torch.full_like(x, CHARGE_UNKNOWN), out)
    return out


def peak_noise(x, mz=0., intensity=0., *, generator=None):
    """Scheme 2 of casmi.spectrum_likelihood.peak_noise (S233): each peak's fraction token moves one ten-thousandth up or
    down with chance `mz`, each intensity bucket one bucket with chance `intensity`. A peak's fraction is the fraction
    token that an intensity token follows; precursor and mass pairs are followed by something else and never move."""
    import torch
    is_intensity = (x >= INTENSITY0) & (x < INTENSITY0 + INTENSITY)
    is_fraction = (x >= FRAC0) & (x < FRAC0 + FRAC)
    is_fraction[:, :-1] &= is_intensity[:, 1:]
    is_fraction[:, -1] = False
    out = x
    for chance, where, first, count in ((mz, is_fraction, FRAC0, FRAC), (intensity, is_intensity, INTENSITY0, INTENSITY)):
        if chance:
            moved = x + torch.randint(0, 2, x.shape, device=x.device, generator=generator) * 2 - 1
            hit = where & (torch.rand(x.shape, device=x.device, generator=generator) < chance) & (moved >= first) & (moved < first + count)
            out = torch.where(hit, moved, out)
    return out


RESIDUAL = 100                                   # replicate tables hold m/z differences of -100..100 ten-thousandths (10 mDa)


def replicate_tables(table, device=None, *, least=2000):
    """(move, missing, residual) tensors for `resample_peaks` from the counts tools/measure_replicate_noise2.py writes,
    per instrument class and energy stated or not (stratum = 2 * instrument + stated): the partner's bucket given a
    peak's bucket, the share of peaks of a bucket without a partner, the m/z difference of matched peaks in
    ten-thousandths. A stratum with fewer than `least` matched peaks takes all strata together. As scheme 1 (S234)."""
    import torch
    strata = 2 * INSTRUMENTS
    move, seen, gone, residual = torch.zeros(strata, 8, 8), torch.zeros(strata, 8), torch.zeros(strata, 8), torch.zeros(strata, 2 * RESIDUAL + 1)
    for entry in table.values():
        k = 2 * int(entry['instrument']) + (entry['energy'] == 'energy stated')
        move[k] += torch.tensor(entry['move'], dtype=torch.float); seen[k] += torch.tensor(entry['seen'], dtype=torch.float)
        gone[k] += torch.tensor(entry['missing'], dtype=torch.float)
        for d, count in entry['residual'].items():
            if abs(int(d)) <= RESIDUAL:
                residual[k, int(d) + RESIDUAL] += count
    thin = move.sum((1, 2)) < least
    move[thin], seen[thin], gone[thin], residual[thin] = move.sum(0), seen.sum(0), gone.sum(0), residual.sum(0)
    move = torch.where((move.sum(2) == 0)[..., None], torch.eye(8).expand(strata, 8, 8), move)
    residual[residual.sum(1) == 0, RESIDUAL] = 1.
    out = move / move.sum(2, keepdim=True), gone / seen.clamp(min=1.), residual / residual.sum(1, keepdim=True)
    return tuple(t.to(device) for t in out)


def resample_peaks(x, n, s, tables, *, share=1., drop=1., generator=None):
    """Scheme 2 of casmi.spectrum_likelihood.resample_peaks (S234): with chance `share` a row is shown as another
    measurement drawn peak by peak from the replicate tables of its acquisition's instrument class and energy state:
    a peak is left out with the measured chance for its bucket (times `drop`; an acquisition never loses all its
    peaks), a kept peak's bucket is drawn from the partner buckets of its bucket and the acquisition put back on its
    strongest peak, and its m/z moves by a drawn matched difference in ten-thousandths (the whole number carries; a
    move that would put two peaks of an acquisition out of ascending order is not made). x: padded rows, n: lengths,
    s: starts; returns (x, n, s) with the row shortened by three tokens a peak left out. The same limits as scheme 1:
    peaks that appear only in the other measurement are not emulated."""
    import torch
    move, missing, residual = tables
    rows, width = x.shape
    column = torch.arange(width, device=x.device)[None]
    token = x.clone()
    is_intensity = (x >= INTENSITY0) & (x < INTENSITY0 + INTENSITY) & (column < n[:, None]) & (column >= 2)
    picked = torch.rand(rows, device=x.device, generator=generator) < share
    at = (is_intensity & picked[:, None]).nonzero()
    r, p = at[:, 0], at[:, 1]
    ok = (x[r, p - 1] >= FRAC0) & (x[r, p - 1] < FRAC0 + FRAC) & (x[r, p - 2] >= WHOLE0) & (x[r, p - 2] < WHOLE0 + WHOLE)
    r, p = r[ok], p[ok]
    if not len(r):
        return x, n, s

    def label_before(first, count):
        mine = (x >= first) & (x < first + count)
        where = torch.where(mine, column, -1).cummax(1).values
        return torch.where(where >= 0, torch.gather(x, 1, where.clamp(min=0)), torch.full_like(x, -1))
    instrument, energy = label_before(INSTRUMENT0, INSTRUMENTS)[r, p], label_before(ENERGY0, ENERGY)[r, p]
    stratum = 2 * torch.where(instrument >= 0, instrument - INSTRUMENT0, torch.zeros_like(instrument)) + ((energy >= 0) & (energy != ENERGY_UNKNOWN))
    blocks = (x == PK).cumsum(1)
    segment = r * (int(blocks.max()) + 1) + blocks[r, p]
    segments = int(segment.max()) + 1
    bucket = x[r, p] - INTENSITY0
    mz = (x[r, p - 2] - WHOLE0) * 10000 + x[r, p - 1] - FRAC0
    gone = torch.rand(len(r), device=x.device, generator=generator) < drop * missing[stratum, bucket]
    kept_in = torch.zeros(segments, device=x.device, dtype=torch.long).scatter_add_(0, segment, (~gone).long())
    gone &= kept_in[segment] > 0
    keep = ~gone
    new_bucket = torch.multinomial(move[stratum, bucket], 1, generator=generator)[:, 0]
    low = torch.full((segments,), INTENSITY, device=x.device, dtype=torch.long).scatter_reduce_(0, segment[keep], new_bucket[keep], 'amin')
    new_bucket = (new_bucket - low[segment]).clamp(0, INTENSITY - 1)
    moved = (mz + torch.multinomial(residual[stratum], 1, generator=generator)[:, 0] - RESIDUAL).clamp(0, WHOLE * 10000 - 1)
    k = keep.nonzero()[:, 0]
    for _ in range(2):
        bad = (segment[k][1:] == segment[k][:-1]) & (moved[k][1:] <= moved[k][:-1])
        back = torch.cat([k[1:][bad], k[:-1][bad]])
        moved[back] = mz[back]
    bad = (segment[k][1:] == segment[k][:-1]) & (moved[k][1:] <= moved[k][:-1])
    if bad.any():
        broken = torch.zeros(segments, device=x.device, dtype=torch.bool)
        broken[segment[k[1:][bad]]] = True
        moved = torch.where(broken[segment], mz, moved)
    token[r, p] = INTENSITY0 + new_bucket
    token[r, p - 1] = FRAC0 + moved % 10000
    token[r, p - 2] = WHOLE0 + moved // 10000
    stay = torch.ones_like(x, dtype=torch.bool)
    for back in range(3):
        stay[r[gone], p[gone] - back] = False
    lost = ~stay
    order = torch.argsort(lost.to(torch.int8), dim=1, stable=True)
    token = torch.gather(token, 1, order)
    n_new = n - lost.sum(1)
    token = torch.where(column < torch.minimum(n_new, torch.full_like(n_new, width))[:, None], token, torch.full_like(token, PAD))
    return token, n_new, s - (lost & (column < s[:, None])).sum(1)


def write_beam(model, prefixes, *, beams=64, max_new=MAX_STRUCTURE + 3, device='cuda', half=True):
    """Beam search for what follows each writing prefix (`p2s_prefix`: it ends in FORM). Per prefix: up to `beams`
    finished continuations as (summed log-probability, tokens without EOS), best first. Only formula and structure
    tokens, SEP, SMILES and EOS can be written; no letter and no '%' as a character (an atom or a ring closure has its
    own token). Uses the cached decoder of scheme 1 (rotary positions and role embeddings included)."""
    import torch
    n = len(prefixes)
    cache = sl._Cache(model, prefixes, device=device, half=half)
    cache.begin(beams, max_new)
    last = cache.first[:, None, :].expand(n, beams, -1)
    vocabulary = last.shape[-1]
    allowed = torch.zeros(vocabulary, dtype=torch.bool, device=device)
    allowed[CHAR0:WHOLE0 + WHOLE] = True
    for c in range(CHARS):
        if chr(32 + c).isalpha() or chr(32 + c) in '%| ':
            allowed[CHAR0 + c] = False
    allowed[[EOS, SEP, SMILES]] = True
    written = torch.zeros((n, beams, max_new + 1), dtype=torch.long, device=device)
    score = torch.full((n, beams), float('-inf'), device=device)
    score[:, 0] = 0.
    done = [[] for _ in range(n)]
    for t in range(max_new + 1):
        logp = torch.log_softmax(last.masked_fill(~allowed, float('-inf')), -1).nan_to_num(nan=float('-inf'))
        top, where = (score[:, :, None] + logp).view(n, beams * vocabulary).topk(beams, dim=1)
        parent, token = torch.div(where, vocabulary, rounding_mode='floor'), where % vocabulary
        written = written.gather(1, parent[:, :, None].expand(-1, -1, max_new + 1)).clone()
        written[:, :, t] = token
        ended = (token == EOS) & torch.isfinite(top)
        for i, b in ended.nonzero().tolist():
            done[i].append((float(top[i, b]), written[i, b, :t].tolist()))
        full = (t + 1 >= max_new) | (cache.start[:, None] + t + 1 >= cache.context)
        score = torch.where(ended | full, torch.full_like(top, float('-inf')), top)
        for i in range(n):                                       # nothing still open can beat what is already finished
            if len(done[i]) >= beams and float(score[i].max()) < sorted(d[0] for d in done[i])[-beams]:
                score[i] = float('-inf')
        if not torch.isfinite(score).any():
            break
        cache.reorder(parent)
        last = cache.step(token)
    return [sorted(d, key=lambda x: -x[0])[:beams] for d in done]
