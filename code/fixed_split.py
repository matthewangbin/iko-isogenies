"""Split the quaternion order modulo a prime and index its Lagrangian planes."""
from math import gcd
from random import SystemRandom

from iko import from_order, order_coordinates


def _multiply(x, y, mod):
    return tuple(tuple(sum(a*b for a, b in zip(row, col)) % mod for col in zip(*y))
                 for row in x)


def _inverse(x, mod):
    size = len(x)
    aug = [list(row) + [int(i == j) for j in range(size)] for i, row in enumerate(x)]
    for j in range(size):
        pivot = next((i for i in range(j, size) if gcd(aug[i][j], mod) == 1), None)
        if pivot is None:
            raise ValueError("singular matrix over the local ring")
        aug[j], aug[pivot] = aug[pivot], aug[j]
        inv = pow(aug[j][j], -1, mod)
        aug[j] = [a*inv % mod for a in aug[j]]
        for i in range(size):
            if i != j:
                factor = aug[i][j]
                aug[i] = [(a-factor*b) % mod for a, b in zip(aug[i], aug[j])]
    return tuple(tuple(row[size:]) for row in aug)


def _sqrt_prime(n, ell, rng):
    """Tonelli--Shanks at a known odd prime; return None for a nonsquare."""
    n %= ell
    if n == 0:
        return 0
    if pow(n, (ell-1)//2, ell) != 1:
        return None
    if ell % 4 == 3:
        return pow(n, (ell+1)//4, ell)
    odd, power = ell-1, 0
    while odd % 2 == 0:
        odd //= 2
        power += 1
    while True:
        d = rng.randrange(1, ell)
        if pow(d, (ell-1)//2, ell) != 1:
            break
    c, t, r = pow(d, odd, ell), pow(n, odd, ell), pow(n, (odd+1)//2, ell)
    while t != 1:
        s, test = 0, t
        while test != 1:
            s += 1
            test = test*test % ell
        b = pow(c, 1 << (power-s-1), ell)
        c = b*b % ell
        r, t, power = r*b % ell, t*c % ell, s
    return r


def _split_parameters(p, ell, rng):
    if ell == 2:
        # a² + b² = -p mod 8 supplies the half-integral order-basis matrices.
        return (0 if -p % 8 == 1 else 2), 1
    while True:
        a = rng.randrange(ell)
        b = _sqrt_prime(-p-a*a, ell, rng)
        if b is not None:
            return a, b


class SplitOrder:
    """Coordinates for the maximal order modulo a prime ell different from p."""

    def __init__(self, p, ell, rng=None):
        self.p, self.ell = p, ell
        n = ell
        a, b = _split_parameters(p, ell, rng if rng is not None else SystemRandom())
        if ell == 2:
            def half(v):
                if v % 2:
                    raise ArithmeticError("incorrect 2-adic order splitting")
                return (v//2) % n
        else:
            two_inv = pow(2, -1, n)
            def half(v):
                return v*two_inv % n
        # Flatten 1, i, (i+j)/2, (1+ij)/2 in row-major order.
        images = ((1, 0, 0, 1), (0, -1, 1, 0),
                  (half(a), half(b-1), half(b+1), half(-a)),
                  (half(1-b), half(a), half(a), half(1+b)))
        self._forward = tuple(zip(*images))
        self._reverse = _inverse(self._forward, n)

    def image(self, q):
        z = order_coordinates(q)
        if any(a.denominator != 1 for a in z):
            raise ValueError("expected an integral quaternion")
        v = [sum(a*int(b) for a, b in zip(row, z)) % self.ell
             for row in self._forward]
        return (v[0], v[1]), (v[2], v[3])

    def preimage(self, block):
        v = [a for row in block for a in row]
        return from_order([sum(a*b for a, b in zip(row, v)) % self.ell
                           for row in self._reverse])

    def matrix(self, A):
        blocks = [[self.image(q) for q in row] for row in A]
        return tuple(tuple(blocks[i//2][j//2][i%2][j%2] for j in range(4))
                     for i in range(4))


def symplectic_basis(A, split):
    n = split.ell
    h = split.matrix(A)
    omega = (h[1], tuple(-v for v in h[0]), h[3], tuple(-v for v in h[2]))
    units = [tuple(int(i == j) for j in range(4)) for i in range(4)]

    def pair(v, w):
        return sum(v[i]*omega[i][j]*w[j] for i in range(4) for j in range(4)) % n

    i, j = next((i, j) for i in range(4) for j in range(i+1, 4) if omega[i][j] % n)
    x = units[i]
    y = tuple(a*pow(omega[i][j], -1, n) % n for a in units[j])
    rest = []
    for k, w in enumerate(units):
        if k not in (i, j):
            a, b = pair(w, y), pair(x, w)
            rest.append(tuple((c-a*z-b*t) % n for c, z, t in zip(w, x, y)))
    u, v = rest
    inverse = pow(pair(u, v), -1, n)
    return tuple(zip(x, u, y, (t*inverse % n for t in v)))


def plane_count(ell):
    return (ell + 1) * (ell*ell + 1)


def plane_at(basis, ell, index):
    """Return two columns spanning the indexed plane in the original coordinates."""
    if not 0 <= index < plane_count(ell):
        raise IndexError("plane index out of range")
    if index == 0:
        columns = ((0, 0), (0, 0), (1, 0), (0, 1))
    elif index <= ell*(ell+1):
        direction, c = divmod(index-1, ell)
        if direction < ell:
            # e=(1,t), h=(1,0), and (-t,1) spans the annihilator of e.
            columns = ((1, 0), (direction, 0), (c, -direction), (0, 1))
        else:
            columns = ((0, 0), (1, 0), (0, -1), (c, 0))
    else:
        digits = index - 1 - ell*(ell+1)
        digits, a = divmod(digits, ell)
        c, b = divmod(digits, ell)
        columns = ((1, 0), (0, 1), (a, b), (b, c))
    return _multiply(basis, columns, ell)
