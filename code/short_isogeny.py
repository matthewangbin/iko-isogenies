"""Short polarized isogenies between two prescribed superspecial surfaces."""
from iko import order_coordinates, star
from linear_degree import linear_connection
from random_inputs import random_pair


def short_isogeny(A, B, p, *, seed=None):
    """Return (g, N) with g H1 g† = N H0 and 1 <= N < p.

    A and B are the starting and target IKO matrices H0 and H1.
    In the supplied markings, the isogeny acts on columns by r = star(g).
    """
    column_map, degree = linear_connection(A, B, p, seed=seed)
    return star(column_map), degree


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p", type=int, default=59, help="prime characteristic, 3 mod 4")
    parser.add_argument("--seed", type=int, help="reproduce the input matrices and search")
    args = parser.parse_args()
    A, B = random_pair(args.p, seed=args.seed)
    g, N = short_isogeny(A, B, args.p, seed=args.seed)
    entries = [[list(map(int, order_coordinates(x))) for x in row] for row in g]
    print(json.dumps({"g": entries, "N": N}))
