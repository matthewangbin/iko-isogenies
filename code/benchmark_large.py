"""Run or verify the large-parameter experiments in Section 5."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import flint
import reduction
from fixed_degree import FixedDegreeSampler, sample_isogeny
from fixed_split import plane_at
from iko import I, from_order, order_coordinates, star, validate_form, verify
from lattice import vectors_below
from linear_degree import short_lattice
from random_inputs import random_pair
from reduction import linear_matrix
from short_isogeny import short_isogeny


PARAMETERS = ((2**127 - 1, 2**128 - 159),
              (2**256 - 2**32 - 977, 2**255 - 19),
              (2**521 - 1, 2**512 - 569))
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "experiments" / "large"
MASTER_SEED = 20261206


def encode(matrix):
    return [[list(map(int, order_coordinates(x))) for x in row] for row in matrix]


def decode(matrix):
    return tuple(tuple(from_order(x) for x in row) for row in matrix)


def jobs():
    """The two short cases use the same target, also the starting form for sampling."""
    seeds = Random(MASTER_SEED)
    for p, ell in PARAMETERS:
        for pair in range(4):
            input_seed = seeds.getrandbits(128)
            a, b = random_pair(p, seed=input_seed)
            for kind in ["fixed"] * 5 + ["general", "square"]:
                meta = dict(kind=kind, p=p, pair=pair, input_seed=input_seed,
                            seed=seeds.getrandbits(128))
                if kind == "fixed":
                    yield meta, b, ell
                else:
                    yield meta, a if kind == "general" else I, b


def measure_short(a, b, p, seed):
    """Measure the two stages inside a single call to the public implementation."""
    reducer = reduction.reduce_polarization
    reduction_ns = 0

    def timed_reducer(form, p):
        nonlocal reduction_ns
        start = perf_counter_ns()
        result = reducer(form, p)
        reduction_ns += perf_counter_ns() - start
        return result

    with patch.object(reduction, "reduce_polarization", timed_reducer):
        start = perf_counter_ns()
        g, degree = short_isogeny(a, b, p, seed=seed)
        elapsed = perf_counter_ns() - start
    return g, degree, elapsed, reduction_ns


def run_case(meta, a, arg):
    p, seed = meta["p"], meta["seed"]
    if meta["kind"] == "fixed":
        degree = arg
        start = perf_counter_ns()
        g, b = sample_isogeny(a, degree, p, seed=seed)
        elapsed = perf_counter_ns() - start
        timing = {}
    else:
        b = arg
        g, degree, elapsed, reduce_ns = measure_short(a, b, p, seed)
        timing = dict(reduction_ns=reduce_ns)
    return dict(meta, source=encode(a), target=encode(b), g=encode(g),
                N=degree, elapsed_ns=elapsed, **timing)


def has_nonzero_minor(matrix, ell):
    for i, j in combinations(range(len(matrix)), 2):
        for k, l in combinations(range(len(matrix[0])), 2):
            if (matrix[i][k]*matrix[j][l] - matrix[i][l]*matrix[j][k]) % ell:
                return True
    return False


def check_kernel(a, r, ell, p, seed):
    """Verify that the actual kernel is the indexed plane in the prepared coordinates."""
    sampler = FixedDegreeSampler(a, ell, p, seed=seed)
    index = sampler.rng.randrange(sampler.count)
    plane = plane_at(sampler.basis, ell, index)
    image = sampler.split.matrix(r)
    killed = all(sum(x*y for x, y in zip(row, col)) % ell == 0
                 for row in image for col in zip(*plane))
    if not (killed and has_nonzero_minor(plane, ell) and has_nonzero_minor(image, ell)):
        raise ArithmeticError("kernel differs from the selected plane")


def is_jacobian(h, p):
    """Detect integral projections via trace-zero self-adjoint involutions 2P-I."""
    basis, gram = short_lattice(h, h, p, I)
    for coords, degree in vectors_below(gram, 1):
        if degree == 1:
            u = linear_matrix(basis, coords)
            if all((x - y) % 2 == 0 for row_u, row_i in zip(encode(u), encode(I))
                   for entry_u, entry_i in zip(row_u, row_i) for x, y in zip(entry_u, entry_i)):
                return False
    return True


def check(row, meta, a, arg):
    if any(row[k] != v for k, v in meta.items()) or row["elapsed_ns"] <= 0:
        raise ValueError("record differs from the experiment design")
    p, degree = meta["p"], row["N"]
    b, r = decode(row["target"]), star(decode(row["g"]))
    validate_form(a, p)
    validate_form(b, p)
    if row["source"] != encode(a) or not verify(a, b, r, degree, p):
        raise ValueError("invalid input or polarization certificate")
    if meta["kind"] == "fixed":
        if degree != arg:
            raise ValueError("unexpected prescribed degree")
        check_kernel(a, r, degree, p, meta["seed"])
    elif b != arg or degree >= p or not 0 < row["reduction_ns"] < row["elapsed_ns"]:
        raise ValueError("invalid short-isogeny record")
    if meta["kind"] == "square" and row["jacobian_target"] != is_jacobian(b, p):
        raise ValueError("incorrect target classification")


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["p"], row["kind"]].append(row)
    summary = []
    for (p, kind), group in groups.items():
        ms = lambda values: round(median(values) / 1e6, 3)
        item = dict(p_bits=p.bit_length(), kind=kind, count=len(group),
                    median_ms=ms(r["elapsed_ns"] for r in group))
        if kind == "fixed":
            item["N_bits"] = group[0]["N"].bit_length()
        else:
            ratios = [r["N"] / p for r in group]
            item.update(below_p=sum(r["N"] < p for r in group),
                        below_p_3_4=sum(r["N"]**4 <= p**3 for r in group),
                        ratio_min=min(ratios), ratio_max=max(ratios),
                        reduction_ms=ms(r["reduction_ns"] for r in group),
                        search_ms=ms(r["elapsed_ns"] - r["reduction_ns"] for r in group))
            if kind == "square":
                item["jacobian_targets"] = sum(r["jacobian_target"] for r in group)
        summary.append(item)
    return summary


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    directory = args.directory
    records = directory / "records.jsonl"
    summary_file = directory / "summary.json"
    if args.action == "run":
        rows = []
        for meta, a, arg in jobs():
            row = run_case(meta, a, arg)
            if meta["kind"] == "square":
                row["jacobian_target"] = is_jacobian(arg, meta["p"])
            check(row, meta, a, arg)
            rows.append(row)
            if meta["kind"] == "square":
                print(f"Checked {meta['p'].bit_length()}-bit pair {meta['pair']+1}/4", flush=True)
        directory.mkdir(parents=True, exist_ok=True)
        records.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows),
                           encoding="utf-8")
        save(summary_file, summarize(rows))
        save(directory / "environment.json",
             dict(python=platform.python_version(), python_flint=flint.__version__,
                  platform=platform.platform(), machine=platform.machine(),
                  processor=platform.processor(), master_seed=MASTER_SEED))
    else:
        rows = [json.loads(line) for line in records.read_text(encoding="utf-8").splitlines()]
        for row, (meta, a, arg) in zip(rows, jobs(), strict=True):
            check(row, meta, a, arg)
        if summarize(rows) != json.loads(summary_file.read_text(encoding="utf-8")):
            raise ValueError("summary differs from the certified records")
    print(f"Verified {len(rows)} isogenies.")


if __name__ == "__main__":
    main()
