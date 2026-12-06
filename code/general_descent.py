"""Search the full quaternionic orthogonal complement of short columns."""
from fractions import Fraction
from itertools import combinations
from math import isqrt
from random import Random, SystemRandom

from flint import fmpz_mat

from iko import (I, O_BASIS, ZERO, add, bar, from_order, mul, norm, order_coordinates,
                 q, validate_form, verify)
from lattice import reduce_gram, vectors_below


def _image(H, v, p):
    return tuple(add(mul(row[0], v[0], p), mul(row[1], v[1], p)) for row in H)


def _pair(v, image, p):
    return add(mul(bar(v[0]), image[0], p), mul(bar(v[1]), image[1], p))


def _column(z):
    return from_order(z[:4]), from_order(z[4:])


def _combine(z, basis):
    return tuple(sum(c*x for c, x in zip(z, col)) for col in zip(*basis))


def _gaussian(n, rng):
    """A bounded sum-of-two-squares search. Every positive answer is exact."""
    for y in range(min(8, isqrt(n))+1):
        x = isqrt(n-y*y)
        if x*x+y*y == n:
            return q(x, y)
    if n % 4 != 1:
        return None
    # For a prime n=1 mod 4 each uniform nonzero base has probability 1/2
    # of giving a square root of -1; validate everything for composite n.
    for _ in range(6):
        w = pow(rng.randrange(1, n), (n-1)//4, n)
        if w*w % n != n-1:
            continue
        a, b = n, min(w, n-w)
        while b*b > n:
            a, b = b, a % b
        y = isqrt(n-b*b)
        if y*y+b*b == n:
            return q(b, y)
    return None


def orthogonal_connection(H, p, *, trials=64, seed=0, radius=2, columns=3, stats=None):
    """Return the least verified connection sampled, or None after the fixed budget.

    Each column searched receives the specified number of random complement
    trials in addition to the basis and two-term probes. Upper bounds passed
    implicitly by earlier candidates never change correctness.
    """
    validate_form(H, p)
    if trials < 0 or radius < 1 or columns < 1:
        raise ValueError("expected a nonnegative trial count and positive radius and column count")
    rng = SystemRandom() if seed is None else Random(seed)
    basis = [(u, ZERO) for u in O_BASIS] + [(ZERO, u) for u in O_BASIS]
    images = [_image(H, v, p) for v in basis]
    full = [[_pair(v, image, p)[0] for image in images] for v in basis]
    red, transform = reduce_gram(full)
    z, m = min(vectors_below(red, red[0][0]), key=lambda obj: obj[1])
    first = [(_combine(z, transform), int(m))]
    first += [(tuple(t), int(red[i][i])) for i, t in enumerate(transform)]
    selected, best = [], None
    for row, m in first:
        v = _column(row)
        # Quaternionically proportional columns have the same complement.
        if any(norm(_pair(w, _image(H, v, p), p), p) == n*m for w, n in selected):
            continue
        selected.append((v, m))
        equations = [[int(c) for c in order_coordinates(_pair(v,img,p))] for img in images]
        echelon, change = fmpz_mat(equations).hnf(transform=True)
        kernel = [[int(n) for n in row] for row, eq in zip(change.tolist(),echelon.tolist())
                  if not any(eq)]
        if len(kernel) != 4:
            raise ArithmeticError("expected rank-four orthogonal complement")
        gram = [[Fraction(sum(a*sum(b*full[i][j] for j,b in enumerate(y))
                                  for i,a in enumerate(x)), m)
                 for y in kernel] for x in kernel]
        G, U = reduce_gram(gram)
        units = [tuple(int(i==j) for j in range(4)) for i in range(4)]
        deterministic = list(units)
        for e, f in combinations(units, 2):
            deterministic.extend(tuple(x+sgn*y for x,y in zip(e,f)) for sgn in (-1,1))
        for z in deterministic + [tuple(rng.randint(-radius,radius) for _ in range(4))
                                  for _ in range(trials)]:
            r = sum(x*sum(y*g for y,g in zip(z, grow)) for x,grow in zip(z,G))
            if r <= 0 or r.denominator != 1 or (best is not None and m*r >= best[1]):
                continue
            r = int(r)
            alpha = _gaussian(r, rng)
            if alpha is None:
                continue
            w = _column(_combine(_combine(z,U),kernel))
            R = tuple((mul(a,alpha,p),b) for a,b in zip(v,w))
            if not verify(I,H,R,m*r,p):
                raise ArithmeticError("orthogonal-column pullback failed")
            best = R, m*r
        if len(selected) >= columns or (best is not None and best[1] == 1):
            break
    if stats is not None:
        stats.update(first_minimum=first[0][1], columns=len(selected))
    return best
