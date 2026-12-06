"""Independent marked IKO polarizations for examples and experiments."""
from math import isqrt
from random import Random, SystemRandom

from flint import fmpz

from iko import form, from_order, norm


def next_prime_3mod4(lower):
    """First prime greater than lower and congruent to three modulo four."""
    q = lower + (2 - lower) % 4 + 1
    while not fmpz(q).is_prime():
        q += 4
    return q


def composite_form(p, primes, rng):
    """Build (s,h; bar(h),t) with s the product of two distinct auxiliary primes."""
    q, r = primes
    s = q * r
    while True:
        b, c, d = (rng.randrange(s) for _ in range(3))
        # In the order basis, 4 norm(h) = (2a+d)^2 + (2b+c)^2 + p(c^2+d^2).
        square = -4 - (2*b + c)**2 - p*(c*c + d*d)
        roots = []
        for ell in primes:
            root = pow(square, (ell + 1)//4, ell)
            if (root*root - square) % ell:
                break
            sign = rng.getrandbits(1)
            if root == 0 and sign:
                break
            roots.append(-root if sign else root)
        if len(roots) == 2:
            break
    # Combine the roots for 2a+d by CRT and take centered order coordinates.
    first, second = roots
    root = first + q * ((second-first) * pow(q, -1, r) % r)
    a = (root-d) * pow(2, -1, s) % s
    h = from_order([(x+s//2) % s - s//2 for x in (a, b, c, d)])
    return form(s, h, int((1 + norm(h, p)) // s))


def _random_forms(p, count, seed):
    if type(p) is not int or p <= 3 or p % 4 != 3 or not fmpz(p).is_prime():
        raise ValueError("expected a prime p > 3 congruent to 3 modulo 4")
    rng = SystemRandom() if seed is None else Random(seed)
    pool = []
    q = isqrt(p)
    while len(pool) < 4:
        q = next_prime_3mod4(q)
        if q != p:
            pool.append(q)
    return tuple(composite_form(p, sorted(rng.sample(pool, 2)), rng)
                 for _ in range(count))


def random_polarization(p, *, seed=None):
    """Draw one positive unimodular IKO matrix for the given characteristic."""
    return _random_forms(p, 1, seed)[0]


def random_pair(p, *, seed=None):
    """Draw two independent marked polarizations; their isomorphism classes have unequal weights."""
    return _random_forms(p, 2, seed)
