"""Exact integer lattice arithmetic for positive rational Gram matrices (row bases)."""
from fractions import Fraction
from math import isqrt, lcm

from flint import fmpz_mat


def reduce_gram(gram):
    """Return the reduced Gram matrix and integer T with Gred = T G T^t."""
    denominator = lcm(*(x.denominator for row in gram for x in row))
    integer_gram = fmpz_mat([[int(x * denominator) for x in row] for row in gram])
    reduced, transform = integer_gram.lll(transform=True, rep="gram", gram="exact")
    if transform * integer_gram * transform.transpose() != reduced:
        raise ArithmeticError("inconsistent Gram basis change")
    return ([[Fraction(int(x), denominator) for x in row] for row in reduced.tolist()],
            [[int(x) for x in row] for row in transform.tolist()])


def vectors_below(gram, cap, *, node_budget=None, centered=False):
    """Yield nonzero lattice vectors and norms. Optional [remaining_nodes] is shared."""
    rank = len(gram)
    # LDL^t: norm(z) = sum_i d_i (z_i + sum_{j>i} L_ji z_j)^2.
    lower = [[Fraction(0)] * rank for _ in range(rank)]
    diagonal = []
    for i in range(rank):
        lower[i][i] = 1
        for j in range(i):
            prior = sum(lower[i][k] * lower[j][k] * diagonal[k] for k in range(j))
            lower[i][j] = (Fraction(gram[i][j]) - prior) / diagonal[j]
        d = Fraction(gram[i][i]) - sum(lower[i][k]**2 * diagonal[k] for k in range(i))
        if d <= 0:
            raise ValueError("expected a positive definite Gram matrix")
        diagonal.append(d)
    z = [0] * rank

    def visit(i, partial):
        if node_budget is not None:
            if node_budget[0] <= 0:
                return
            node_budget[0] -= 1   # Count every recursion node, even an empty interval.
        if i < 0:
            if partial:
                yield tuple(z), partial
            return
        center = -sum((lower[j][i] * z[j] for j in range(i+1, rank)), Fraction(0))
        a, b = center.as_integer_ratio()
        radius_squared = (cap - partial) * b*b / diagonal[i]
        radius = isqrt(radius_squared.numerator // radius_squared.denominator)
        lower_bound, upper_bound = -((radius-a)//b), (a+radius)//b
        values = range(lower_bound, upper_bound+1)
        if centered and lower_bound <= upper_bound:
            middle = (2*a+b) // (2*b)
            span = max(upper_bound-middle, middle-lower_bound)
            values = (k for delta in range(span+1)
                      for k in ((middle,) if delta == 0 else (middle-delta,middle+delta))
                      if lower_bound <= k <= upper_bound)
        for value in values:
            if node_budget is not None and node_budget[0] == 0:
                return
            z[i] = value
            yield from visit(i-1, partial + diagonal[i]*(value-center)**2)

    yield from visit(rank-1, Fraction(0))



def shortest_vector(gram):
    """Return integral coefficients in the original basis and their minimum squared norm."""
    reduced, transform = reduce_gram(gram)
    z, value = min(vectors_below(reduced, reduced[0][0]), key=lambda item: item[1])
    return tuple(sum(a*b for a, b in zip(z, column)) for column in zip(*transform)), value
