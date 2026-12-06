"""Exact arithmetic for polarized isogenies on a supersingular product.

Supply a known prime p > 3 congruent to 3 mod 4. Each quaternion stores
its coefficients on (1,i,j,ij), where i^2=-1, j^2=-p, and ji=-ij.
Coefficients must be integers or fractions.Fraction. Matrices act on columns.
"""

from fractions import Fraction
from functools import reduce
from math import gcd


def q(a=0, b=0, c=0, d=0):
    return (a, b, c, d)


ZERO = q()
ONE = q(1)
I = ((ONE, ZERO), (ZERO, ONE))
O_BASIS = (ONE, q(0, 1), q(0, Fraction(1, 2), Fraction(1, 2)),
           q(Fraction(1, 2), 0, 0, Fraction(1, 2)))


def bar(x):
    a, b, c, d = x
    return (a, -b, -c, -d)


def add(x, y):
    return tuple(a + b for a, b in zip(x, y))


def scale(x, n):
    return tuple(n * y for y in x)


def norm(x, p):
    a, b, c, d = x
    return a*a + b*b + p*(c*c + d*d)


def mul(x, y, p):
    a, b, c, d = x
    e, f, g, h = y
    return (a*e-b*f-p*(c*g+d*h), a*f+b*e+p*(c*h-d*g),
            a*g+c*e+d*f-b*h, a*h+d*e+b*g-c*f)


def order_coordinates(x):
    a, b, c, d = x
    return (a - d, b - c, 2*c, 2*d)


def in_order(x):
    return (len(x) == 4 and all(isinstance(y, (int, Fraction)) for y in x)
            and all(y.denominator == 1 for y in order_coordinates(x)))


def from_order(coords):
    a, b, c, d = coords
    return q(a + Fraction(d, 2), b + Fraction(c, 2), Fraction(c, 2), Fraction(d, 2))


def star(A):
    return tuple(tuple(bar(A[j][i]) for j in range(2)) for i in range(2))


def matmul(A, B, p):
    return tuple(tuple(add(mul(A[i][0], B[0][j], p), mul(A[i][1], B[1][j], p))
                       for j in range(2)) for i in range(2))


def congruence(H, R, p):
    return matmul(star(R), matmul(H, R, p), p)


def scale_matrix(A, n):
    return tuple(tuple(scale(x, n) for x in row) for row in A)


def form(s, h, t):
    return ((q(s), h), (bar(h), q(t)))


def validate_form(H, p):
    """Check the maximal-order and polarization conditions for a supplied prime."""
    if type(p) is not int or p <= 3 or p % 4 != 3:
        raise ValueError("expected a prime p > 3 congruent to 3 mod 4")
    if len(H) != 2 or any(len(row) != 2 for row in H):
        raise ValueError("expected two rows and two columns")
    if any(not in_order(x) for row in H for x in row):
        raise ValueError("matrix entry outside the prescribed maximal order")
    s, h, t = H[0][0][0], H[0][1], H[1][1][0]
    if (s <= 0 or t <= 0 or tuple(H[0][0]) != q(s) or tuple(H[1][1]) != q(t)
            or bar(h) != tuple(H[1][0]) or s*t - norm(h, p) != 1):
        raise ValueError("expected a positive unimodular Hermitian form")


def verify(A, B, R, N, p):
    """Check integrality and the exact polarized pullback equation R† B R = N A."""
    return (isinstance(N, (int, Fraction)) and N > 0 and N.denominator == 1
            and all(in_order(x) for row in R for x in row)
            and congruence(B, R, p) == scale_matrix(A, N))


def _nearest(x):
    # Ties towards +infinity in both Gaussian coordinates.
    return (2*x.numerator + x.denominator) // (2*x.denominator)


def gaussian_connection(H, p):
    """Return an integral R and the exact family minimum N with R† H R = N I."""
    validate_form(H, p)
    s, h, t = int(H[0][0][0]), H[0][1], int(H[1][1][0])
    # On Gaussian columns the off-diagonal of H restricts to its 1,i components.
    # Keep the two current basis columns u,v along with their Gaussian Gram data.
    u, v = (ONE, ZERO), (ZERO, ONE)
    C, D = Fraction(h[0]), Fraction(h[1])
    S, T = s, t
    while True:
        m, n = _nearest(C / S), _nearest(D / S)
        z = q(m, n)
        v = tuple(add(b, scale(mul(a, z, p), -1)) for a, b in zip(u, v))
        T = T - 2*(m*C+n*D) + S*(m*m+n*n)
        C, D = C-S*m, D-S*n
        if T >= S:
            break
        u, v = v, u
        S, T, D = T, S, -D
    a, b = u
    R = ((a, scale(add(scale(bar(b), t), mul(h, bar(a), p)), -1)),
         (b, add(mul(bar(h), bar(b), p), scale(bar(a), s))))
    N = int(S)
    if not verify(I, H, R, N, p):
        raise ArithmeticError("Gaussian connection failed its certificate")
    return R, N


def remove_content(R, N):
    """Divide out the largest central integer keeping all entries in the order."""
    c = reduce(gcd, (int(v) for row in R for x in row for v in order_coordinates(x)), 0)
    if not c or N % (c*c):
        raise ArithmeticError("matrix content is inconsistent with reduced degree")
    return scale_matrix(R, Fraction(1, c)), N // (c*c)


def gaussian_pair(A, B, p):
    """Compose through the product and remove common matrix content."""
    RA, m = gaussian_connection(A, p)
    RB, n = gaussian_connection(B, p)
    adjoint = matmul(star(RA), A, p)
    R, N = remove_content(matmul(RB, adjoint, p), m*n)
    if not verify(A, B, R, N, p):
        raise ArithmeticError("pair connection failed its certificate")
    return R, N
