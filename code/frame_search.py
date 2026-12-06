"""Match two orthogonal quaternionic frames by a bounded Gaussian norm search."""
from math import isqrt
from random import Random, SystemRandom

from frame import _frame
from general_search import _sum_squares
from iko import (I, ONE, ZERO, from_order, matmul, norm, q, remove_content,
                 star, validate_form, verify)


def _match_degree(d, p, trials, rng):
    gaussian = _sum_squares(d, rng, probes=6)
    if gaussian is not None:
        return q(*gaussian), ONE

    # 4*d*k^2-p is positive and 1 mod 4 throughout this interval.
    first = isqrt(p // (4*d)) + 1
    last = p.bit_length()**2 * first
    initial = range(first, min(first+8, last+1))
    samples = [rng.randint(first, last) for _ in range(trials)]
    for k in sorted([*initial, *samples]):
        f = 4*d*k*k - p
        gaussian = _sum_squares(f, rng, probes=6)
        if gaussian is None:
            continue
        a, b = gaussian
        if a % 2:
            a, b = b, a
        # In the prescribed order, (i+j)/2 is integral. Here a is even, b odd.
        x = from_order((a//2, (b-1)//2, 1, 0))
        return x, q(k)
    return None


def frame_search(A, B, p, *, trials=64, seed=None):
    """Return a verified map or None after the specified random trial budget."""
    validate_form(A, p)
    validate_form(B, p)
    if trials < 0:
        raise ValueError("the random trial budget must be nonnegative")
    if A == B:
        return I, 1
    VA, ma, da, _ = _frame(A, p)
    VB, mb, db, _ = _frame(B, p)
    rng = SystemRandom() if seed is None else Random(seed)
    result = _match_degree(da*db, p, trials, rng)
    if result is None:
        return None
    x, y = result
    if norm(x, p) != da*db*norm(y, p):
        raise ArithmeticError("invalid matched quaternion norms")
    diagonal = ((x, ZERO), (ZERO, y))
    R = matmul(matmul(VB, diagonal, p), matmul(star(VA), A, p), p)
    R, n = remove_content(R, int(ma*mb*norm(x, p)))
    if not verify(A, B, R, n, p):
        raise ArithmeticError("incorrect matched frame certificate")
    return R, n
