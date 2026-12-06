"""Reduction and short polarized isogenies in integral quaternionic coordinates."""

from fractions import Fraction
from math import gcd

from flint import fmpz_mat

from commuting import commuting_connection
from frame import frame_connection
from frame_search import frame_search
from general_descent import orthogonal_connection
from general_search import pair_candidate
from iko import (I, O_BASIS, ONE, ZERO, add, bar, congruence, from_order,
                 gaussian_connection, gaussian_pair, matmul, mul, norm, order_coordinates,
                 q, scale, star, validate_form, verify)
from lattice import shortest_vector


def _nearest(x):
    return (2*x.numerator + x.denominator) // (2*x.denominator)


def _shear(H, p):
    """Choose the nearest element to -h/s in the four order cosets."""
    s = H[0][0][0]
    x = scale(H[0][1], Fraction(-1, s))
    candidates = []
    for c in (0, 1):
        for d in (0, 1):
            shifts = [Fraction(k, 2) for k in (d, c, c, d)]
            z = tuple(_nearest(y-shift)+shift for y, shift in zip(x, shifts))
            candidates.append(z)
    z = min(candidates, key=lambda z: norm(add(x, scale(z, -1)), p))
    return ((ONE, z), (ZERO, ONE)), ((ONE, scale(z, -1)), (ZERO, ONE))


def _scalar_shortest(H, p):
    s, h, t = H[0][0][0], H[0][1], H[1][1][0]
    cross = [mul(bar(u), h, p)[0] for u in O_BASIS]
    gram = [[s*mul(bar(u), v, p)[0] for v in O_BASIS]+[b]
            for u,b in zip(O_BASIS, cross)]
    gram.append(cross + [t])
    coords, value = shortest_vector(gram)
    return from_order(coords[:4]), int(coords[4]), int(value)


def _bezout(a, b):
    oldr, r, oldx, x, oldy, y = a, b, 1, 0, 0, 1
    while r:
        quot = oldr // r
        oldr, r, oldx, x, oldy, y = r, oldr-quot*r, x, oldx-quot*x, y, oldy-quot*y
    return (oldx, oldy) if oldr > 0 else (-oldx, -oldy)


def reduce_polarization(H, p):
    """Return (reduced representative, U, inverse U) with Hred = U† H U.

    Swaps and scalar-column basis changes after the initial ordering must
    cut the first diagonal by a factor of at least 4/3.
    """
    validate_form(H, p)
    U, Ui = I, I
    swap = ((ZERO, ONE), (ONE, ZERO))

    def change(W, Wi):
        nonlocal H, U, Ui
        H = congruence(H, W, p)
        U, Ui = matmul(U, W, p), matmul(Wi, Ui, p)

    if H[1][1][0] < H[0][0][0]:
        change(swap, swap)
    while True:
        W, Wi = _shear(H, p)
        if W != I:
            change(W, Wi)
        s = H[0][0][0]
        if 4*H[1][1][0] <= 3*s:
            change(swap, swap)
            continue
        a, b, n = _scalar_shortest(H, p)
        anorm = int(norm(a, p))
        if 4*n > 3*s or gcd(anorm, b) != 1:
            return H, U, Ui
        x, y = _bezout(anorm, b)
        W = ((a, q(-y)), (q(b), scale(bar(a), x)))
        Wi = ((scale(bar(a), x), q(y)), (q(-b), a))
        change(W, Wi)


def _scalar_connection(H, p):
    a, integer_b, n = _scalar_shortest(H, p)
    b, h = q(integer_b), H[0][1]
    second_top = scale(add(scale(b, H[1][1][0]), mul(h, bar(a), p)), -1)
    second_bottom = add(mul(bar(h), b, p), scale(bar(a), H[0][0][0]))
    return ((a, second_top), (b, second_bottom)), n


def section_connection(H, p):
    """Complete a short commuting column into an isogeny from the square."""
    if H == I:
        return I, 1
    candidates = (_scalar_connection(H, p), commuting_connection(H, p), gaussian_connection(H, p))
    return min(candidates, key=lambda pair: pair[1])


def product_connection(H, p, *, trials=64, seed=None):
    """Connection I -> H, including transport through the change of basis."""
    if trials < 0:
        raise ValueError("expected a nonnegative trial budget")
    return _from_square(H, reduce_polarization(H, p), p, trials, seed)


def _from_square(H, reduction, p, trials, seed):
    if H == I:
        return I, 1
    reduced, U, _ = reduction
    choices = [
        section_connection(reduced, p),
        frame_connection(I, reduced, p),
        frame_search(I, reduced, p, trials=trials, seed=seed),
        orthogonal_connection(reduced, p, trials=trials, seed=seed),
    ]
    R, n = min((pair for pair in choices if pair is not None), key=lambda pair: pair[1])
    candidate = matmul(U, R, p), n
    if reduced != H:
        candidate = min((candidate, section_connection(H, p)), key=lambda pair: pair[1])
    # The rational middle parameter may have denominators when the image is integral.
    R, n = candidate
    answer = candidate
    if n > 1:
        for direction in O_BASIS[1:]:
            basis, gram = middle_lattice(I, 1, R, n, I, p, direction=direction)
            coordinates, value = shortest_vector(gram)
            if value < answer[1]:
                answer = linear_matrix(basis, coordinates), int(value)
    if not verify(I, H, *answer, p):
        raise ArithmeticError("invalid product connection")
    return answer


def linear_matrix(matrices, coords):
    return tuple(tuple(tuple(sum(c*M[i][j][k] for c,M in zip(coords, matrices))
                                 for k in range(4)) for j in range(2)) for i in range(2))


def middle_lattice(RA, mA, RB, mB, A, p, *, direction=O_BASIS[1]):
    """Integral basis and norm Gram for a saturated quadratic-order family A -> B.

    The initial similarities RA,RB have domain I. Coordinates on the
    returned basis are integers. The default middle order is Gaussian.
    """
    units = [ONE, direction]
    columns = [(u, ZERO) for u in units] + [(ZERO, u) for u in units]
    bases = [((a, scale(bar(b), -1)), (b, bar(a))) for a,b in columns]
    adj = matmul(star(RA), A, p)
    images = [matmul(RB, matmul(V, adj, p), p) for V in bases]
    rows = [[int(c) for row in X for entry in row for c in order_coordinates(entry)]
            for X in images]
    # Rational coordinates giving integral images form the dual of the
    # lattice generated by the columns of this integer matrix.
    hnf = fmpz_mat(rows).transpose().hnf().tolist()
    column_lattice = fmpz_mat([row for row in hnf if any(row)])
    dual = column_lattice.inv().transpose().tolist()
    transform = [[Fraction(int(x.numerator), int(x.denominator)) for x in row] for row in dual]
    source_gram = [[mA*mB*sum(mul(bar(x), y, p)[0] for x,y in zip(u,v))
                    for v in columns] for u in columns]
    gram = [[sum(a*b*source_gram[k][l] for k,a in enumerate(row) for l,b in enumerate(col))
             for col in transform] for row in transform]
    return [linear_matrix(images, row) for row in transform], gram


def reduced_connection(A, B, p, *, trials=64, seed=None, stats=None):
    """Return R,N with R† B R = N A, using trials random draws per search."""
    if trials < 0:
        raise ValueError("expected a nonnegative trial budget")
    validate_form(A, p)
    validate_form(B, p)
    if A == B:
        if stats is not None:
            stats.update(method="identity")
        return I, 1
    reduced_B = reduce_polarization(B, p)
    RB, mB = _from_square(B, reduced_B, p, trials, seed)
    if A == I:
        if stats is not None:
            stats.update(method="product", m_B=mB)
        return RB, mB
    reduced_A = reduce_polarization(A, p)
    RA, mA = _from_square(A, reduced_A, p, trials, seed)
    Ar, _, UAi = reduced_A
    Br, UB, _ = reduced_B
    candidates = []
    direct_maps = [
        ("matched frames", frame_connection(Ar, Br, p)),
        ("sampled frames", frame_search(Ar, Br, p, trials=trials, seed=seed)),
        ("orthogonal matching", pair_candidate(Ar, Br, p, radius=2, trials=trials, seed=seed)),
    ]
    for label, result in direct_maps:
        if result is not None:
            matrix, degree = result
            transported = matmul(UB, matmul(matrix, UAi, p), p)
            candidates.append((transported, degree, label))
    for index, direction in enumerate(O_BASIS[1:], 1):
        basis, gram = middle_lattice(RA, mA, RB, mB, A, p, direction=direction)
        coords, value = shortest_vector(gram)
        candidates.append((linear_matrix(basis, coords), int(value),
                           f"quadratic middle {index}"))
    original, degree = gaussian_pair(A, B, p)
    candidates.append((original, degree, "original Gaussian pair"))
    R, n, method = min(candidates, key=lambda item: item[1])
    if not verify(A, B, R, n, p):
        raise ArithmeticError("invalid general connection")
    if stats is not None:
        stats.update(method=method, m_A=mA, m_B=mB)
    return R, n
