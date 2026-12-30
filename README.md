# How long does a nudged figure-eight stay together?

Certified stability times for nine periodic orbits of the three-body problem.
Solution to problem [PC-14359](https://openrsi.foundation/openrsi-physics/commons/p/PC-014359/) of Physics Commons (OpenRSI-Physics).

**The full proof is in [`paper/paper.pdf`](paper/paper.pdf)** (23 pages). Its LaTeX source is next to it (`main.tex`, `proof.tex`, `any.tex`, `refs.tex`). This repository has the programs, the certified data, the logs and a set of checks.

## The question

Three bodies with masses 1, 1, m move in a plane (G = 1, no angular momentum). Nine known periodic orbits start from the positions (-1,0), (1,0), (0,0) and are linearly stable; the best known is the figure-eight.
P is the return map to the moments at which the bodies are in line, and each orbit is a fixed point of a power P^K. In canonical coordinates z = (z1, z2) in which the linear part of P^K is a pair of rotations, the problem asks for

- a certified number N(r, R) of iterations ("laps") during which every point of the ball |z| <= r stays in the ball |z| <= R, and
- which of the nine orbits have a certified bound N >= exp(c r^-a) for all small r, with explicit c and a.

## The answer

**1. All nine orbits have such an exponential bound, with a = 2/3** (Theorems 1 and 3). For every 0 < r <= r_max, every point with |z| <= r stays in |z| <= max(2r, C r^(1/3)) for at least exp(c r^(-2/3)) laps.

| orbit | K | twist | r_max | c | C |
|---|---|---|---|---|---|
| **figure-eight** | 3 | indefinite | 3.49e-3 | 1.53e-4 | 2.81e-2 |
| moth I | 8 | definite | 7.56e-6 | 1.16e-4 | 2.42e-3 |
| moth II | 14 | indefinite | 9.46e-7 | 6.94e-7 | 3.29e-5 |
| butterfly III | 12 | definite | 2.95e-8 | 1.71e-6 | 7.88e-5 |
| bumblebee | 33 | definite | 1.18e-7 | 3.95e-6 | 2.13e-4 |
| orbit 9 | 24 | indefinite | 2.36e-7 | 1.23e-6 | 4.54e-5 |
| orbit 10 | 24 | indefinite | 1.51e-5 | 2.61e-6 | 3.39e-4 |
| m = 97/80 | 8 | indefinite | 7.56e-6 | 2.05e-5 | 6.59e-4 |
| m = 31/16 | 7 | definite | 1.89e-6 | 4.06e-5 | 1.02e-3 |

The outer radius is part of the statement: it is max(2r, C r^(1/3)), which goes to 0 with r, and not a fixed multiple of r.
The exponential bound is the better one only at very small r (below about 4e-10 for the figure-eight). Near r_max it holds but says little.

**2. At radii one can picture, other bounds are much better** (Theorem 2, and Table 3 of the paper for the other orbits). For the figure-eight: N(0.00238, 0.0028) >= 1.8e11 laps, N(0.0005, 0.001) >= 3.8e17, N(0.00005, 0.0001) >= 1.9e27.

**3. What this means for three bodies** (Theorems 4 and 5, Corollary 17). This part goes beyond the problem. Unit of length: the outer bodies are 2 apart when the three are in line. In brackets: three Suns, one astronomical unit.

| change to the figure-eight | size | it stays for at least | within |
|---|---|---|---|
| every position and velocity, any direction in space | 1.68e-4 (25,130 km and 5.0 m/s) | 1.652e10 laps (16.4 billion years) | 0.0136, up to a rotation and a change of scale by 0.19 % |
| the same, in the plane and without spin | 2.5e-4 (37,300 km and 7.4 m/s) | 1.8e11 laps (178 billion years) | 0.0111, scale 0.3 % |
| the position of one body only, any direction | 5.97e-4 (89,300 km) | 4.13e10 laps (41 billion years) | 0.0136, scale 0.19 % |

## How the proof works

1. Enclose the return maps by polynomials with error bounds (degree 20 for the figure-eight, 8 to 12 for the others), with two programs that share no code: method A in double-double arithmetic, method B in integers.
2. Radii one can picture: approximate conserved quantities. The computer bounds how much they change per lap.
3. All small radii: one normal form of finite order, then a Nekhoroshev argument with the geometry of rational frequencies (Lochak). It has twelve explicit conditions, (C1) to (C12), which are checked for all cut-offs at once. It needs no sign of the twist, so it also covers the figure-eight.
4. Any direction in space: a map in seven variables, with the spin as three of them.

| claim | where in the paper | data | programs |
|---|---|---|---|
| Theorems 1 and 3 (all small r) | sections 6 and 7, conditions (C1) to (C12) | `results/nf_*`, `final.json`, `statement.json` | `src/certify.py`, `final.py`, `combine.py`, `theorem2.py` |
| Theorem 2 and Table 3 (explicit radii) | section 5 | `results/laps_*`, `sweep_G.pkl` | `src/laps.py`, `sweep.py`, `apint.py` |
| maps | sections 3 and 4 | `results/G_n20.npz`, `P_*`, `jet_*` | `src/eightmap.py`, `maprun.py` (A), `jets.py` (B) |
| Theorem 4, Corollary 17 (any direction) | section 9 | `results/map3_*`, `J3_*`, `main3_*`, `last_step_*.json` | `src3d/` |
| Theorem 5 (plane, no spin) | section 8 | `results/physical.json` | `src/physical.py` |

## Check it

Python 3 with the packages in `requirements.txt` (`pip install -r requirements.txt`). Tested with Python 3.14 on Windows.

    python check_all.py

runs 14 checks in one to two minutes on a laptop with 14 cores (longer on a small machine). Its output is [`check_output.txt`](check_output.txt). Among them: the twelve conditions by a second program written from the text of the paper; the twist of all nine orbits from method B alone, by another algorithm; a comparison with intervals that Kapela and Simó published in 2017; 50-digit integrations of Newton's equations from random points against the maps; and the numbers and tables of the paper, which must come out unchanged.

    python check_all.py again eight space

recomputes the figure-eight results from scratch in a separate folder and compares them with the stored ones (31 minutes on a laptop with 14 cores and 16 GB; the result is in [`log.md`](log.md)). Other names: `moth1 moth2 butterfly3 bumblebee h9 h10 m97_80 m31_16` (`h9` and `h10` are orbits 9 and 10).

The last step in Lean (from the computed bounds to the times in the table above): with Lean 4.37.1 and Mathlib v4.37.1, inside the Mathlib folder,

    lake env lean <path to this repository>/lean/LastStep.lean

It takes about ten seconds (a few minutes the first time, while Mathlib is read from disk) and prints only the list of axioms. `lean/altered.py` makes twelve altered copies with a claim that is too good or an assumption that is missing; Lean rejects all of them.

## Step by step

| step | command | time |
|---|---|---|
| fixed point and frame of the figure-eight | `src/section.py`, `src3d/frame.py` (add `write` to store) | seconds |
| orbits with 30 digits | `src/orbits.py 10 <name>` | 1 to 3 min |
| maps, method A | `src/eightmap.py 20 48 1e-29 7`; `src/maprun.py 10 12 6 <name>` (`eight:6` for the figure-eight, `10 8 5 bumblebee`) | 1 to 9 min |
| maps, method B | `src/jets.py 11 <name>` | 1 to 20 min |
| normal forms | `src/certify.py G 20 20`; `src/certify.py <name> 12 18` (bumblebee: `8 18`) | 1 to 6 min |
| laps at given radii | `src/laps.py G 20 20`; `src/laps.py <name> 12 12` (bumblebee: `8 8`); `src/sweep.py` | seconds |
| all small radii | `src/final.py`, `src/combine.py` (the parameters in `final.py` were found with `src/search.py`; how they were found does not matter for the proof) | seconds |
| from nudges to the section and back, plane | `src/physical.py 2.5e-4 2.8e-3 8` | 1 min |
| any direction: map | `src3d/map3.py 16 8 9 9 30 1e-25` | 6 min |
| any direction: integrals, laps | `src3d/final3.py J map3_n16_8_9.npz 9`, `main map3_n16_8_9.npz 9 14 18`, `laps map3_n16_8_9.npz 14 18 1.68e-4` | 10 min |
| any direction: way in, way out | `src3d/phys3.py in 1.68e-4 80 10`, `out 1.59e-3 1.69e-3 8.9e-4`; one body: `src3d/one3.py in q 5.97e-4 80 10` | 1 min |
| tables and figures | `src/tables.py`, `src/figures.py` | seconds |

Every program has a line at its top that says how to call it. `results/physical3.json` collects the printed results of `phys3.py` and of the last row of `final3.py laps`. The `.pkl` files are plain Python dictionaries written by these programs; as with any pickle, open them only if you trust the source, or make them again. `check/*.txt` and `results/log/` are the logs of the original runs.

`paper/paper.pdf` was made from the LaTeX source with a small converter (KaTeX and a browser), because there is no LaTeX on the laptop. The `.tex` files have not been compiled with LaTeX.

## What is not proved, and what was not checked

- **No person has checked the derivations or the programs line by line yet, the author included.** They were made with an AI system (see below). All checks so far are by programs, by two proof checkers for the last step, and by AI.
- Lean checked **the last step only**: the bounds computed by the programs are assumptions there. Theorems 1 to 3 are not covered by Lean.
- The map in seven variables was enclosed by one program (method A). The planar maps were enclosed by two.
- The compiler (numba) and the floating-point unit are trusted.
- The statements are about Newton's equations for point masses, and for the figure-eight the three masses are exactly equal.
- That *some* exponential bound holds for the figure-eight follows qualitatively from known theorems. New, as far as our literature searches of 28 and 30 December 2026 show, are the explicit certified constants for these orbits, the numbers at practical radii, and their translation into displacements.

## Sources

The problem page, and the report it comes from: [Go Check Yourself, gcy-p75-3body-dual-kam-v1](https://gocheckyourself.org/reports/gcy-p75-3body-dual-kam-v1/) ([doi:10.5281/zenodo.24634224](https://doi.org/10.5281/zenodo.24634224)). The initial conditions of the orbits are from there.
Published intervals for the figure-eight, used only for comparison: T. Kapela, C. Simó, [arXiv:1105.3235](https://arxiv.org/abs/1105.3235).
All other references are in the paper.

## How this was made

Luciano Lilloy chose the problem and directed the work. The derivations, the programs and the text were produced with the AI system Claude (model Claude Opus 5.6, in Claude Code), on one laptop, between 28 and 30 December 2026. [`log.md`](log.md) tells what was done when, and what went wrong on the way. [`trace/`](trace/) has excerpts from the record of the session itself, with the original times.

## Licence

Text, figures and data: CC BY 4.0. Programs (`.py`, `.lean`): Apache License 2.0. See [`LICENSE`](LICENSE).
