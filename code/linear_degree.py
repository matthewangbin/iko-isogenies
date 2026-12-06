"""Shorten a certified isogeny on a rank-three section of a degree lattice."""
from fractions import Fraction
from math import lcm

from flint import fmpz_mat

from iko import (O_BASIS, ZERO, add, bar, form, matmul, mul, remove_content,
                 scale, star, validate_form, verify)
from lattice import reduce_gram, vectors_below
from reduction import linear_matrix, reduced_connection


def short_lattice(A, B, p, R):
    """Return an LLL basis of integral maps Y and their reduced-degree Gram matrix.

    The input R is a certified map A -> B. The Hermitian matrix R† B Y
    is orthogonal to A for the bilinear form of the Hermitian determinant.
    """
    inverse_a = form(A[1][1][0], scale(A[0][1], -1), A[0][0][0])
    left = matmul(star(R), B, p)
    units, rows = [], []
    for i in range(2):
        for j in range(2):
            for u in O_BASIS:
                y = tuple(tuple(u if (a, b) == (i, j) else ZERO
                                for b in range(2)) for a in range(2))
                h = matmul(left, y, p)
                cross = add(h[0][1], scale(bar(h[1][0]), -1))
                s = matmul(inverse_a, h, p)
                tr = s[0][0][0] + s[1][1][0]
                rows.append((*h[0][0][1:], *h[1][1][1:], *cross, tr))
                units.append(y)
    den = lcm(*(v.denominator for row in rows for v in row))
    eqs = fmpz_mat([[int(den*v) for v in row] for row in rows])
    echelon, transform = eqs.hnf(transform=True)
    basis = [linear_matrix(units, tuple(map(int, c)))
             for c, row in zip(transform.tolist(), echelon.tolist()) if not any(row)]
    if len(basis) != 5:
        raise ArithmeticError("unexpected dimension of the degree lattice")
    images = [matmul(B, y, p) for y in basis]
    gram = [[Fraction(sum(mul(bar(x[k][0]), by[k][0], p)[0] for k in range(2)),
                      A[0][0][0]) for by in images] for x in basis]
    reduced, change = reduce_gram(gram)
    return [linear_matrix(basis, c) for c in change], reduced


def linear_connection(A, B, p, *, trials=64, seed=None, initial=None, stats=None):
    """Return R,N with R† B R = N A and 1 <= N < p, in the supplied markings."""
    if initial is None:
        initial = reduced_connection(A, B, p, trials=trials, seed=seed)
    else:
        validate_form(A, p)
        validate_form(B, p)
    r, degree = initial
    if not verify(A, B, r, degree, p):
        raise ValueError("invalid initial map")
    r, degree = remove_content(r, int(degree))
    sequence = [degree]
    first_below_p = 0 if degree < p else None
    while degree > 1:
        basis, gram = short_lattice(A, B, p, r)
        section = [row[:3] for row in gram[:3]]
        c, length = min(vectors_below(section, section[0][0]), key=lambda x: x[1])
        if length.denominator != 1:
            raise ArithmeticError("nonintegral reduced degree")
        candidate, new_degree = remove_content(linear_matrix(basis[:3], c), int(length))
        if new_degree >= degree:
            if degree >= p:
                raise ArithmeticError("ternary step failed the required decrease")
            break
        if not verify(A, B, candidate, new_degree, p):
            raise ArithmeticError("invalid ternary shortening step")
        old_degree = degree
        r, degree = candidate, new_degree
        sequence.append(degree)
        if first_below_p is None and degree < p:
            first_below_p = len(sequence)-1
        if old_degree < p and 8*degree > 7*old_degree:
            break
    if stats is not None:
        stats.update(degrees=sequence, steps=len(sequence)-1, first_below_p=first_below_p)
    return r, degree
