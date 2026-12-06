# Polarized isogenies in IKO coordinates

This repository implements two algorithms for superspecial principally polarized abelian surfaces in the quaternionic coordinates of Ibukiyama, Katsura and Oort (IKO).

| Given | Returned | Equation |
| --- | --- | --- |
| Starting form $H_1$ and prime reduced degree $N\ne p$ | A sampled isogeny $g$ and its target form $H_2$ | $gH_2g^\dagger=NH_1$ |
| Starting and target forms $H_0,H_1$ | A short isogeny $g$ and its reduced degree $1\leq N<p$ | $gH_1g^\dagger=NH_0$ |

In both routines the forward map on column vectors is $r=g^\dagger$. The geometric degree of the isogeny is $N^2$. The first routine assigns equal probability to each of the $(N+1)(N^2+1)$ geometric kernels, counting quotients up to polarized isomorphism of the target. Distinct kernels can have isomorphic targets.

## Install

The experiments use CPython 3.12 and python-flint for exact integer and lattice arithmetic. From the root of this repository, run

```sh
python -m pip install -r requirements.txt
```

## Run the two algorithms

The following commands use the 127-bit characteristic $p=2^{127}-1$. The first samples at prime reduced degree $N=2^{61}-1$ from a generated starting form. The second generates a pair of forms and returns the short map between them. Each command prints JSON. Supply a seed to repeat a calculation.

```sh
python code/fixed_degree.py --p 170141183460469231731687303715884105727 --N 2305843009213693951 --seed 17
python code/short_isogeny.py --p 170141183460469231731687303715884105727 --seed 21
```

### Supply your own forms

Use a prime $p>3$ congruent to $3$ modulo $4$. An input form has positive integer diagonal entries $s,t$ and an upper-right quaternion $\alpha$ with $st-\mathrm{norm}(\alpha)=1$. The lower-left entry is $\bar\alpha$. On the command line, `fixed_degree.py --H1 s b0 b1 b2 b3 t` takes the four coordinates of $\alpha$ in the maximal-order basis $(1,i,(i+j)/2,(1+ij)/2)$. JSON matrix entries use this same order basis.

The Python function `form(s, from_order([b0, b1, b2, b3]), t)` constructs a form from these entries. Use `I` for the product principal polarization. For example, from the repository root:

```python
import sys
sys.path.insert(0, "code")

from fixed_degree import sample_isogeny
from iko import I, form, from_order, star, verify
from short_isogeny import short_isogeny

p, N = 2**127 - 1, 2**61 - 1
H1 = form(2, from_order([1, 0, 1, 0]), 1 + 2**124)
g, H2 = sample_isogeny(H1, N, p, seed=17)
assert verify(H1, H2, star(g), N, p)

g, degree = short_isogeny(I, H1, p, seed=21)
assert 1 <= degree < p and verify(I, H1, star(g), degree, p)
```

For repeated sampling from the same form and local coordinates, construct `sampler = FixedDegreeSampler(H1, N, p)` from `fixed_degree`. Call `sampler.draw()` for a uniform sample or `sampler.at(index)` for the representative at a given index, with `0 <= index < sampler.count`.

## Reproduce the large-parameter experiments

To verify the archived results with exact arithmetic, then rerun the experiments in a separate directory, use

```sh
python code/benchmark_large.py verify
python code/benchmark_large.py run --directory replay
python code/benchmark_large.py verify --directory replay
```

The benchmark uses characteristics of 127, 256 and 521 bits. At each characteristic it generates four pairs of marked forms $(A,B)$. For each pair it samples five isogenies of the given prime reduced degree from $B$, then computes a short isogeny for $(A,B)$ and one for $(I_2,B)$. The three given prime degrees have 128, 255 and 512 bits, respectively. The input distribution is on marked forms and can assign unequal weights to polarized isomorphism classes.

* [records.jsonl](experiments/large/records.jsonl) stores the seeds, forms, isogeny matrices, degrees and timings for each call. The verifier reconstructs the inputs and checks the quaternionic polarization equation. For prime-degree sampling it also checks that the forward map has the selected plane as its kernel. For each pair starting at $I_2$, it tests the target for a nontrivial self-adjoint idempotent. All twelve targets are geometrically indecomposable and hence Jacobians.
* [summary.json](experiments/large/summary.json) groups the records by characteristic and algorithm. It gives median wall-clock times and, for short isogenies, the extrema of $N/p$ and the number of outputs meeting $N\le p^{3/4}$.
* [environment.json](experiments/large/environment.json) records the software environment and master seed. Timings cover the public algorithm calls, including their internal checks. Input generation and the separate certificate checks take place outside the timer.

## Source layout

| File | Purpose |
| --- | --- |
| [fixed_degree.py](code/fixed_degree.py) | Sample a kernel and return the target form and map |
| [fixed_split.py](code/fixed_split.py), [fixed_marking.py](code/fixed_marking.py) | Enumerate isotropic planes by index and lift the selected plane to an integral marking |
| [short_isogeny.py](code/short_isogeny.py) | Compute a short map between prescribed forms |
| [reduction.py](code/reduction.py), [linear_degree.py](code/linear_degree.py) | Reduce the two forms, construct an initial map and shorten it |
| [iko.py](code/iko.py), [lattice.py](code/lattice.py) | Quaternion arithmetic, matrix verification and lattice routines |
| [random_inputs.py](code/random_inputs.py), [benchmark_large.py](code/benchmark_large.py) | Generate marked input forms and reproduce the measurements |
