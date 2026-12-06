"""Commuting-column construction for an IKO target on the elliptic square."""
from fractions import Fraction


from iko import (I, ONE, O_BASIS, ZERO, add, bar, mul, scale, validate_form, verify)
from lattice import shortest_vector


def _imag_inner(x, y, p):
    return x[1]*y[1] + p*(x[2]*y[2] + x[3]*y[3])


def _order_element(coefficients, basis):
    return tuple(sum(c*v[k] for c, v in zip(coefficients, basis)) for k in range(4))


def commuting_lattice(H, p):
    """Choose the direction of minimum Gram determinant; return its lift, bound D, Gram."""
    validate_form(H, p)
    h = H[0][1]
    lifts = O_BASIS[1:]  # A basis of the order modulo central integers.
    height = 1 + _imag_inner(h, h, p)
    products = [_imag_inner(h, v, p) for v in lifts]
    directions = [[height*_imag_inner(v, w, p) - products[i]*products[j]
                   for j, w in enumerate(lifts)] for i, v in enumerate(lifts)]
    coefficients, determinant_root = shortest_vector(directions)
    u = _order_element(coefficients, lifts)
    basis = [(0, ONE), (0, u), (1, ONE), (1, u)]
    gram = [[mul(bar(v), mul(H[i][j], w, p), p)[0] for j, w in basis]
            for i, v in basis]
    return u, determinant_root, gram


def column_map(H, u, coeffs, p):
    """Complete (a,b) in the basis (1,u) and verify its integral polarized map."""
    x, y, z, w = coeffs
    a = add(scale(ONE, x), scale(u, y))
    b = add(scale(ONE, z), scale(u, w))
    s, t = H[0][0][0], H[1][1][0]
    h = H[0][1]
    second_top = scale(add(scale(bar(b), t), mul(h, bar(a), p)), -1)
    second_bottom = add(mul(bar(h), bar(b), p), scale(bar(a), s))
    R = ((a, second_top), (b, second_bottom))
    Ha = add(scale(a, s), mul(h, b, p))
    Hb = add(mul(bar(h), a, p), scale(b, t))
    length = add(mul(bar(a), Ha, p), mul(bar(b), Hb, p))
    if length[1:] != ZERO[1:] or Fraction(length[0]).denominator != 1:
        raise ArithmeticError("invalid Hermitian length")
    N = int(length[0])
    if not verify(I, H, R, N, p):
        raise ArithmeticError("commuting-column certificate failed")
    return R, N


def commuting_connection(H, p):
    """Return (R,N) from shortest commuting columns for the minimum-determinant direction."""
    u, D, gram = commuting_lattice(H, p)
    coefficients, length = shortest_vector(gram)
    R, N = column_map(H, u, coefficients, p)
    if length != N or N*N > 2*D:
        raise ArithmeticError("commuting-column Hermite bound failed")
    return R, N
