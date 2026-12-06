"""Sample a polarized isogeny of given prime reduced degree in IKO coordinates."""
from fractions import Fraction
from operator import index as integer_index
from random import Random, SystemRandom

from flint import fmpz

from fixed_marking import mark_kernel
from fixed_split import SplitOrder, plane_at, plane_count, symplectic_basis
from iko import congruence, scale_matrix, star, validate_form, verify


def _validated_prime(N, p, factors):
    ell, p = integer_index(N), integer_index(p)
    if p <= 3 or p % 4 != 3 or not fmpz(p).is_prime():
        raise ValueError("expected a prime p > 3 congruent to 3 modulo 4")
    if ell == p or ell < 2 or not fmpz(ell).is_prime():
        raise ValueError("expected a prime reduced degree different from p")
    if factors is not None:  # Compatibility with calls that supplied a prime factorization.
        pairs = factors.items() if hasattr(factors, "items") else factors
        if list(map(tuple, pairs)) != [(ell, 1)]:
            raise ValueError("the supplied factorization must equal [(N, 1)]")
    return ell


def isogeny_count(N, p, *, factors=None):
    """Count the geometric Lagrangian planes at prime reduced degree N."""
    return plane_count(_validated_prime(N, p, factors))


class FixedDegreeSampler:
    """Prepare one integral representative for each geometric kernel, computed on demand."""

    def __init__(self, A, N, p, *, seed=None, factors=None):
        self.N = _validated_prime(N, p, factors)
        self.A, self.p = A, integer_index(p)
        validate_form(A, p)
        self.rng = SystemRandom() if seed is None else Random(seed)
        self.split = SplitOrder(self.p, self.N, self.rng)
        self.basis = symplectic_basis(A, self.split)
        self.count = plane_count(self.N)

    def at(self, index):
        """Return (g, H2) for this kernel, with g H2 g† = N H1."""
        index = integer_index(index)
        if not 0 <= index < self.count:
            raise ValueError("isogeny index out of range")
        kernel = plane_at(self.basis, self.N, index)
        r, adjoint = mark_kernel(kernel, self.split)
        H2 = scale_matrix(congruence(self.A, adjoint, self.p), Fraction(1, self.N))
        validate_form(H2, self.p)
        if not verify(self.A, H2, r, self.N, self.p):
            raise ArithmeticError("invalid polarized quotient")
        return star(r), H2

    def draw(self):
        """Sample uniformly among this preparation's matrix representatives."""
        return self.at(self.rng.randrange(self.count))


def sample_isogeny(A, N, p, *, seed=None, factors=None):
    """For a starting IKO matrix A = H1, return (g, H2) with g H2 g† = N H1."""
    return FixedDegreeSampler(A, N, p, seed=seed, factors=factors).draw()


if __name__ == "__main__":
    import argparse
    import json

    from iko import form, from_order, order_coordinates
    from random_inputs import random_polarization

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p", type=int, required=True, help="prime characteristic, 3 mod 4")
    parser.add_argument("--N", type=int, required=True, help="prime reduced degree, distinct from p")
    parser.add_argument("--H1", type=int, nargs=6, metavar=("A", "B0", "B1", "B2", "B3", "D"),
                        help="input diagonals A,D and upper-right entry in the order basis "
                             "(1, i, (i+j)/2, (1+ij)/2); omit for a random starting form")
    parser.add_argument("--seed", type=int, help="reproduce this draw")
    args = parser.parse_args()
    try:
        if args.H1 is None:
            H1 = random_polarization(args.p, seed=args.seed)
        else:
            a, *beta, d = args.H1
            H1 = form(a, from_order(beta), d)
        g, H2 = sample_isogeny(H1, args.N, args.p, seed=args.seed)
    except ValueError as exc:
        parser.error(str(exc))

    def coordinates(matrix):
        return [[list(map(int, order_coordinates(x))) for x in row] for row in matrix]

    print(json.dumps({"p": args.p, "N": args.N, "H1": coordinates(H1),
                      "g": coordinates(g), "H2": coordinates(H2)}))
