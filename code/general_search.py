"""Match orthogonal elliptic directions between two arbitrary marked polarizations."""
from fractions import Fraction
from itertools import product
from math import isqrt, lcm
from random import Random, SystemRandom

from flint import fmpz_mat

from iko import (I, O_BASIS, add, bar, form, from_order, mul, matmul,
                 q, remove_content, scale, star, validate_form, verify)
from lattice import reduce_gram, shortest_vector


def _column(H, p):
    basis = [(i, v) for i in range(2) for v in O_BASIS]
    gram = [[mul(bar(v), mul(H[i][j], w, p), p)[0] for j, w in basis]
            for i, v in basis]
    coeffs, value = shortest_vector(gram)
    return (from_order(coeffs[:4]), from_order(coeffs[4:])), int(value)


def _image(H, v, p):
    return tuple(add(mul(h[0], v[0], p), mul(h[1], v[1], p)) for h in H)


def _matrix(row):
    t = [from_order(row[k:k+4]) for k in range(0, 16, 4)]
    return ((t[0], t[1]), (t[2], t[3]))


def _complement(A, B, u, v, p):
    # The row v† B annihilates every image column, and the map kills u.
    bv = _image(B, v, p)
    equations = []
    for j in range(16):
        Y = _matrix([int(k == j) for k in range(16)])
        entries = _image(Y, u, p) + _image(star(Y), bv, p)
        equations.append([a for e in entries for a in e])
    denoms = [lcm(*(Fraction(a).denominator for a in col)) for col in zip(*equations)]
    rows = fmpz_mat([[int(d*a) for a,d in zip(row,denoms)] for row in equations])
    H, U = rows.hnf(transform=True)
    basis = [_matrix([int(x) for x in row]) for row,img in zip(U.tolist(), H.tolist())
             if not any(img)]
    if len(basis) != 4:
        raise ArithmeticError("orthogonal Hom lattice has the wrong rank")
    Ai = form(A[1][1][0], scale(A[0][1], -1), A[0][0][0])
    images = [matmul(matmul(B,Y,p),Ai,p) for Y in basis]
    gram = [[sum(mul(bar(x), y, p)[0] for a,b in zip(X,image)
                 for x,y in zip(a,b)) for image in images] for X in basis]
    G, T = reduce_gram(gram)
    return [_linear(basis, c) for c in T], G


def _linear(basis, c):
    return tuple(tuple(tuple(sum(k*Y[i][j][t] for k,Y in zip(c,basis)) for t in range(4))
                       for j in range(2)) for i in range(2))


def _gmul(a,b):
    return a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0]


def _sum_squares(n, rng, probes=12):
    """Bounded constructive test. All successful representations are exact."""
    factor = (1, 0)
    original = n
    for prime, generator in ((2,(1,1)), (3,None), (5,(2,1)), (7,None),
                             (11,None), (13,(3,2)), (17,(4,1)), (19,None),
                             (23,None), (29,(5,2)), (31,None), (37,(6,1)),
                             (41,(5,4)), (43,None), (47,None)):
        while n % (prime*prime) == 0:
            n //= prime*prime
            factor = (factor[0]*prime, factor[1]*prime)
        if n % prime == 0:
            if generator is None:
                return None
            n //= prime
            factor = _gmul(factor,generator)
    root = isqrt(n)
    if root*root == n:
        answer = _gmul(factor,(root,0))
    else:
        if n % 4 != 1:
            return None
        for _ in range(probes):
            a = pow(rng.randrange(1,n), (n-1)//4, n)
            if (a*a+1) % n:
                continue
            r,b = n,min(a,n-a)
            while b*b > n:
                r,b = b,r%b
            t = isqrt(n-b*b)
            if t*t+b*b == n:
                answer = _gmul(factor,(b,t))
                break
        else:
            return None
    if sum(x*x for x in answer) != original:
        raise ArithmeticError("invalid Gaussian norm representation")
    return answer


def pair_candidate(A,B,p,*,radius=1,trials=64,seed=None,stats=None):
    """Return a matching map, or None when all bounded norm tests miss.

    Examine the signed radius-one box on a reduced basis and extra uniform
    samples from the specified radius. The random seed replays both sampling
    and the modular square-root probes.
    """
    if trials < 0 or radius < 1:
        raise ValueError("invalid sampling budget")
    validate_form(A,p)
    validate_form(B,p)
    if A == B:
        return I,1
    u,s = _column(A,p)
    v,t = _column(B,p)
    basis,G = _complement(A,B,u,v,p)
    au = tuple(bar(a) for a in _image(A,u,p))
    rng = SystemRandom() if seed is None else Random(seed)
    candidates = [c for c in product((-1,0,1),repeat=4) if next((k for k in c if k),0)>0]
    for _ in range(trials):
        c = tuple(rng.randint(-radius,radius) for _ in range(4))
        if any(c):
            candidates.append(c)
    norms = {}
    for c in sorted(candidates):
        h = sum(a*G[i][j]*b for i,a in enumerate(c) for j,b in enumerate(c))
        norms.setdefault(h,[]).append(c)
    best = None
    for h,coordinates in sorted(norms.items()):
        ratio = Fraction(h,s*t)
        # Distinct proposals with equal height still get independent root probes.
        for c in coordinates:
            x = _sum_squares(ratio.numerator,rng)
            if x is not None:
                y = _sum_squares(ratio.denominator,rng)
                if y is not None:
                    break
        else:
            continue
        a,b = _gmul(x,(y[0],-y[1]))
        den = ratio.denominator
        Y = _linear(basis,c)
        degree = h*den*den
        if degree.denominator != 1:
            raise ArithmeticError("unexpected denominator in polarized reduced degree")
        for z in (q(a,b), q(-a,-b), q(-b,a), q(b,-a)):
            R = tuple(tuple(add(mul(mul(v[i],z,p),au[j],p), scale(Y[i][j],den))
                            for j in range(2)) for i in range(2))
            R,N = remove_content(R,int(degree))
            if best is None or N<best[1]:
                best = (R,N)
                if stats is not None:
                    stats.update(height=int(h), denominator=den,
                                 unsaturated_degree=int(degree))
    if best is not None and not verify(A,B,*best,p):
        raise ArithmeticError("orthogonal matching did not produce a polarized map")
    if stats is not None:
        stats.update(s_A=s,s_B=t, distinct_heights=len(norms))
    return best
