"""Heavy atoms a SMILES text has left to place, so a beam writing under a formula can only end with that formula's atoms.
`Head` is the same for a text that writes its formula itself: the budget is the head each text announced.

A `Budget` is made from a formula head ('C10H15N1', casmi.spectrum_likelihood.formula_head) and follows a SMILES one
character at a time: `allowed(c)` says whether the character can come next, `push(c)` returns the state after it,
`complete()` whether the text may end here (every heavy atom placed, no bracket open, no half-written 'Cl' or 'Br').
Only the elements of the head can be written: C N O P S F I as organic or bracket atoms, c n o p s aromatic, Cl and Br
through their second letter, [H] as an explicit hydrogen. Hydrogens are not counted (they follow from the bonds); the
finished structure's formula is checked against the head by the caller. Any other element is refused, so a molecule
with boron, silicon, selenium or a metal cannot be written under a budget.
"""
import re

ORGANIC = {'C': 'C', 'N': 'N', 'O': 'O', 'P': 'P', 'S': 'S', 'F': 'F', 'I': 'I', 'c': 'C', 'n': 'N', 'o': 'O', 'p': 'P', 's': 'S'}
AFTER_SYMBOL = set('@H0123456789+-:]')
LETTERS = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ')


def heavy_counts(head):
    """{'C': 10, 'N': 1} from 'C10H15N1'."""
    return {symbol: int(count) for symbol, count in re.findall(r'([A-Z][a-z]?)(\d+)', head) if symbol != 'H'}


class Budget:
    __slots__ = ('left', 'bracket', 'pending', 'must', 'depth', 'rings', 'last', 'pct')

    def __init__(self, left, bracket=0, pending='', must='', depth=0, rings=frozenset(), last='', pct=''):
        self.left = left          # element -> heavy atoms still to place
        self.bracket = bracket    # 0 outside a bracket, 1 just opened (isotope digits, then the symbol), 2 symbol read
        self.pending = pending    # 'C' right after a carbon that 'l' could still turn into chlorine
        self.must = must          # the one character that has to come next ('l' or 'r')
        self.depth = depth        # branches opened and not yet closed
        self.rings = rings        # ring-closure labels opened and not yet closed
        self.last = last          # what came last outside a bracket: '' nothing, 'a' an atom or ring label, ')' a branch closed, '(' a branch opened, '=' a bond
        self.pct = pct            # a two-digit ring label being read: '%', then '%' and its first digit

    @classmethod
    def of(cls, head):
        return cls(heavy_counts(head))

    def _more(self):
        return any(n > 0 for n in self.left.values())

    def allowed(self, c):
        left = self.left
        if self.must:
            return c == self.must
        if c == 'l':
            return self.pending == 'C' and left.get('Cl', 0) > 0
        if self.pct:                                             # the two digits of a %nn label
            if not c.isdigit():
                return False
            if len(self.pct) == 1:                               # a first digit some label can still follow
                return (self.last == 'a' and self._more()) or any(len(r) == 2 and r[0] == c for r in self.rings)
            return self._label_ok(self.pct[1:] + c)
        if self.bracket == 2:
            return c in AFTER_SYMBOL
        if c in ORGANIC:
            return left.get(ORGANIC[c], 0) > 0 or (c == 'C' and left.get('Cl', 0) > 0)
        if c == 'B':
            return left.get('Br', 0) > 0
        if self.bracket == 1:
            return c == 'H' or c.isdigit()
        if c == '[':                                             # an atom in brackets (an element the budget refuses cannot follow)
            return True
        if c.isdigit():
            return self._label_ok(c)
        if c == '%':
            return (self.last == 'a' and self._more()) or (self.last in ('a', '=') and any(len(r) == 2 for r in self.rings))
        if c == '(':                                             # a branch after an atom (with no heavy atom left it can only hold [H])
            return self.last in ('a', ')')
        if c == ')':
            return self.depth > 0 and self.last in ('a', ')')
        if c in '=#-:/\\$':                                     # a bond leads to an atom or closes a ring
            return self.last in ('a', ')', '(') and (self._more() or bool(self.rings))
        if c == '.':
            return self.last in ('a', ')') and self.depth == 0 and self._more()
        return c not in LETTERS and c != ']'

    def _label_ok(self, label):
        """A ring label after an atom (or a bond): it closes an open ring, or opens one when an atom is still to come."""
        if self.last not in ('a', '='):
            return False
        return label in self.rings or (self._more() and self.last == 'a')

    def key(self):
        """What `allowed` and `complete` depend on: two states with one key permit the same characters."""
        return (self.must, self.pending, self.bracket, tuple(sorted(e for e, n in self.left.items() if n > 0)), any(n < 0 for n in self.left.values()),
                self.depth > 0, tuple(sorted(self.rings)), self.last, self.pct)

    def push(self, c):
        left, bracket, pending, must = self.left, self.bracket, '', ''
        depth, rings, last, pct = self.depth, self.rings, self.last, ''
        if self.must or (c == 'l' and self.pending == 'C'):
            element = 'Cl' if c == 'l' else 'Br'
            left = dict(left)
            if self.pending == 'C':
                left['C'] = left.get('C', 0) + 1                 # the carbon just counted was the first letter of Cl
            left[element] = left.get(element, 0) - 1
            last = 'a'
        elif self.pct:
            if len(self.pct) == 1:
                pct = self.pct + c
            else:
                label = self.pct[1:] + c
                rings = rings - {label} if label in rings else rings | {label}
                last = 'a'
        elif bracket == 2:
            bracket = 0 if c == ']' else 2
            last = 'a' if c == ']' else last
        elif c in ORGANIC or c == 'B':
            if c == 'B' or (c == 'C' and left.get('C', 0) <= 0):
                must = 'r' if c == 'B' else 'l'
            else:
                left = dict(left)
                left[ORGANIC[c]] = left.get(ORGANIC[c], 0) - 1
                pending = 'C' if c == 'C' else ''
            bracket = 2 if bracket == 1 else 0
            last = 'a' if bracket == 0 else last
        elif bracket == 1:
            bracket = 2 if c == 'H' else 1
        elif c == '[':
            bracket = 1
        elif c.isdigit():
            rings = rings - {c} if c in rings else rings | {c}
            last = 'a'
        elif c == '%':
            pct = '%'
        elif c == '(':
            depth, last = depth + 1, '('
        elif c == ')':
            depth, last = depth - 1, ')'
        elif c in '=#-:/\\$':
            last = '='
        elif c == '.':
            last = ''
        return Budget(left, bracket, pending, must, depth, rings, last, pct)

    def complete(self):
        return (not self.bracket and not self.must and not self.pct and not self.depth and not self.rings and self.last in ('a', ')')
                and all(n == 0 for n in self.left.values()))


class Head:
    """The state of a text that announces its own formula: nothing is constrained while the head is written (element
    letters through `push`, each count through `count`); at the bar it becomes the Budget of the head it wrote, so the
    structure can only place the heavy atoms the text itself announced. A text cannot end inside its head."""
    __slots__ = ('text',)
    head = True

    def __init__(self, text=''):
        self.text = text

    def allowed(self, c):
        return True

    def count(self, n):
        return Head(self.text + str(int(n)))

    def push(self, c):
        return Budget.of(self.text) if c == '|' else Head(self.text + c)

    def complete(self):
        return False


def after(head, opening=''):
    """The budget of a formula head after the first characters of a structure have been written under it; None when
    the head's budget does not permit those characters (the opening cannot be written under a budget)."""
    state = Budget.of(head)
    for c in opening:
        if not state.allowed(c):
            return None
        state = state.push(c)
    return state


def follows(head, smiles):
    """True when every character of `smiles` is allowed in turn under the head's budget and the budget ends complete."""
    state = Budget.of(head)
    for c in smiles:
        if not state.allowed(c):
            return False
        state = state.push(c)
    return state.complete()
