"""Lift a geometric Lagrangian plane to an integral quaternionic quotient matrix."""

from iko import I, ONE, ZERO, matmul, q, scale, scale_matrix


def _transvection(i, j, t, split):
    """Lift E_ij(t) modulo n and its inverse to GL_2(O)."""
    n = split.ell
    if i // 2 != j // 2:
        block = tuple(tuple(t % n if (u, v) == (i % 2, j % 2) else 0
                            for v in range(2)) for u in range(2))
        z = split.preimage(block)
        if i < j:
            return ((ONE, z), (ZERO, ONE)), ((ONE, scale(z, -1)), (ZERO, ONE))
        return ((ONE, ZERO), (z, ONE)), ((ONE, ZERO), (scale(z, -1), ONE))
    # The commutator has only the required matrix entry modulo n.
    k = 2 if i < 2 else 0
    a, ai = _transvection(i, k, t, split)
    b, bi = _transvection(k, j, 1, split)
    ab = matmul(a, b, split.p)
    ba = matmul(b, a, split.p)
    return (matmul(ab, matmul(ai, bi, split.p), split.p),
            matmul(ba, matmul(bi, ai, split.p), split.p))


def _lift(operations, split):
    u = ui = I
    for i, j, t in operations:
        if t % split.ell:
            a, ai = _transvection(i, j, t, split)
            u, ui = matmul(a, u, split.p), matmul(ui, ai, split.p)
    return u, ui


def _swap_ops(i, j):
    """Rows i,j become rows j,-i, in that order."""
    return [(i, j, 1), (j, i, -1), (i, j, 1)]


def mark_kernel(plane, split):
    """Lift a row reduction that moves the plane to the first quaternion block."""
    ell, p = split.ell, split.p
    rows = [list(row) for row in plane]
    operations = []
    for j in range(2):
        pivot = next(i for i in range(j, 4) if rows[i][j] % ell)
        if pivot != j:
            rows[j], rows[pivot] = rows[pivot], [-v for v in rows[j]]
            operations.extend(_swap_ops(j, pivot))
        inverse = pow(rows[j][j], -1, ell)
        for i in range(j+1, 4):
            t = -rows[i][j]*inverse % ell
            if t:
                rows[i] = [(v+t*w) % ell for v, w in zip(rows[i], rows[j])]
                operations.append((i, j, t))

    w, wi = _lift(operations, split)
    d = q(ell)
    r = matmul(((d, ZERO), (ZERO, ONE)), w, p)
    adjoint = matmul(wi, ((ONE, ZERO), (ZERO, d)), p)
    if matmul(r, adjoint, p) != scale_matrix(I, ell):
        raise ArithmeticError("invalid scaled inverse")
    return r, adjoint
