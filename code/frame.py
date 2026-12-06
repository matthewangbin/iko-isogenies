"""Polynomial-height matched quaternionic frames for arbitrary marked polarizations."""
from fractions import Fraction
from math import lcm

from flint import fmpz_mat
from iko import (I, ONE, O_BASIS, ZERO, add, bar, from_order, matmul, mul, norm,
                 order_coordinates, q, remove_content, scale, star, verify)
from lattice import shortest_vector


def inner(H, v, w, p):
    return add(*(mul(bar(v[i]), add(*(mul(H[i][j], w[j], p) for j in range(2))), p)
                 for i in range(2)))


def _gram_elements(elements, p):
    return [[mul(bar(x), y, p)[0] for y in elements] for x in elements]


def _combination(coeffs, basis):
    return tuple(sum(c*x[k] for c, x in zip(coeffs, basis)) for k in range(len(basis[0])))


def _col(row):
    return from_order(row[:4]), from_order(row[4:])


def _hnf_split(rows):
    """Unimodular domain coordinates for a quotient and its integral kernel."""
    denominator = lcm(*(x.denominator for row in rows for x in row))
    hnf, change = fmpz_mat([[int(x*denominator) for x in row] for row in rows]).hnf(transform=True)
    image, kernel = [], []
    for row, transformed in zip(hnf.tolist(), change.tolist()):
        (image if any(row) else kernel).append(tuple(int(x) for x in transformed))
    return image, kernel


def short_frame(H, p):
    basis = [(z, ZERO) for z in O_BASIS] + [(ZERO, z) for z in O_BASIS]
    gram = [[inner(H, x, y, p)[0] for y in basis] for x in basis]
    z, m = shortest_vector(gram)
    v = _col(z)
    linear = [inner(H, v, x, p) for x in basis]
    projected = [[m*g-mul(bar(linear[i]), linear[j], p)[0] for j, g in enumerate(row)]
                 for i, row in enumerate(gram)]
    quotient, _ = _hnf_split(projected)
    g = [[sum(x[i]*projected[i][j]*y[j] for i in range(8) for j in range(8))
          for y in quotient] for x in quotient]
    z, d = shortest_vector(g)
    if m*m > p or 2*d > p or m.denominator != 1 or d.denominator != 1:
        raise ArithmeticError("invalid shortest-frame bounds")
    return v, _col(_combination(z, quotient)), int(m), int(d)


def _norm_witness(v, w, d, p):
    a, c = v
    b, e = w
    if a == ZERO:
        a, c, b, e = c, a, e, b
    inv = scale(bar(a), Fraction(1, norm(a, p)))
    schur = add(e, scale(mul(c, mul(inv, b, p), p), -1))
    witness = mul(a, schur, p)
    if norm(witness, p) != d:
        raise ArithmeticError("incorrect quaternionic determinant")
    return witness


def _denominator(qrat):
    return lcm(*(x.denominator for x in order_coordinates(qrat)))


def match_norm(qrat, p):
    """Return integral x,y with norm(x)=norm(qrat)*norm(y), norm(y)<=(p/2)*sqrt(p/2)."""
    t = _denominator(qrat)
    while 2*t > p:
        generators = [*O_BASIS, qrat]
        basis, _ = _hnf_split([order_coordinates(x) for x in generators])
        elements = [_combination(row, generators) for row in basis]
        coeffs, length = shortest_vector(_gram_elements(elements, p))
        delta = _combination(coeffs, elements)
        trace = 2*mul(qrat, bar(delta), p)[0]
        qrat = add(qrat, scale(delta, -Fraction(trace, length)))
        next_t = _denominator(qrat)
        if next_t > t*length or 2*next_t**2 > p*t or next_t >= t:
            raise ArithmeticError("norm reflection failed denominator descent")
        t = next_t
    if t == 1:
        return qrat, ONE
    # Coordinates of qrat*y have to be integers. Solve the four congruences by HNF.
    rows = [tuple(t*k for k in order_coordinates(mul(qrat, z, p))) for z in O_BASIS]
    rows += [tuple(t*int(i==j) for i in range(4)) for j in range(4)]
    _, kernel = _hnf_split(rows)
    coeff_basis = [row[:4] for row in kernel]
    if abs(int(fmpz_mat(coeff_basis).det())) != t*t:
        raise ArithmeticError("incorrect denominator ideal index")
    elements = [from_order(row) for row in coeff_basis]
    coeffs, value = shortest_vector(_gram_elements(elements, p))
    y = _combination(coeffs, elements)
    if 2*value**2 > p*t*t:
        raise ArithmeticError("denominator ideal bound failed")
    return mul(qrat, y, p), y


def _frame(H, p):
    if H == I:
        return I, 1, 1, ONE
    v, w, m, d = short_frame(H, p)
    k = inner(H, v, w, p)
    u = tuple(add(scale(b, m), scale(mul(a, k, p), -1)) for a, b in zip(v, w))
    return tuple(zip(v, u)), m, d, _norm_witness(v, w, d, p)


def frame_connection(A, B, p):
    """All-input degree bound before comparing further verified candidates."""
    VA, ma, da, qa = _frame(A, p)
    VB, mb, db, qb = _frame(B, p)
    x, y = match_norm(mul(qa, qb, p), p)
    diagonal = ((x,ZERO), (ZERO,y))
    R = matmul(matmul(VB, diagonal, p), matmul(star(VA), A, p), p)
    R, n = remove_content(R, int(ma*mb*norm(x,p)))
    if not verify(A, B, R, n, p):
        raise ArithmeticError("incorrect matched frame certificate")
    return R, n
