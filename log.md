# Work log

Problem PC-14359. Luciano Lilloy chose the problem and directed the work; the AI system Claude (Claude Opus 5.6 in Claude Code) did the derivations, the programs, the computing and the text on one laptop (Intel i7-13650HX, 14 cores, 16 GB).
Times are UTC, taken from the record of the session. Excerpts of that record are in [`trace/`](trace/). The proof took about 8 hours of work in all, the computing included; the first complete version (nine orbits, nudges in the plane) about 5 hours.
Commands are in `README.md` ("Step by step"); logs of the final runs are in `results/log/` and `check/*.txt`.

## 28 December 2026: the problem itself

**14:04 to 14:10, choice.** No submission named PC-14359. Neighbouring problems (tori, volumes) already had some.

**14:15 to 14:37, first numbers, not rigorous.** Period, symplecticity and twist of the figure-eight. The twist determinant came out as -15.30307931668, as published. The twist is indefinite: there is a direction inside the physical region in which the usual argument fails. The cubic term there is clearly not zero, which should save the proof.

**14:38 to 15:09, method A for the figure-eight.** Power series with double-double coefficients and one error bound per degree.
- Failed: the search for step sizes never ended, because the error bars were part of it. Now it runs without them, and the certified run follows.
- Failed: "no earlier crossing" on the full polydisc. It is certified on half the radius, and all later statements stay inside.
- Failed: scaling 2^-5 (crossing time not enclosed). 2^-6 works, with the last expansion centred at the crossing.
- Result: map of degree 20, 9 minutes; errors below 6e-16 in every degree, 2e-9 for the tail.

**15:09 to 15:20, laps at given radii** from approximate integrals. An error grew by a factor of about 2 per degree when it was carried through the recursion; two ways of bounding it are used now ("float" and "exact"), and the better one is taken.

**15:13 to 15:25, idea for all small radii.** One normal form of finite order, then rational approximations of the frequencies (Lochak), with the quadratic and the cubic part of the twist. No assumption about the exact rotation numbers. First version: exponent 1/3; after sharpening two steps 1/2; at 16:37 the final 2/3.
- The cubic coefficients were too uncertain in ordinary double precision (+-190). The normal form now runs in double-double (+-0.002).

**15:18 to 16:10, the other eight orbits.** They are longer (up to 63.5 units of time) and come close to collision (down to 0.0083).
- Failed: the error grew with the square of the size of the frame. Cure: orthogonal frames in every step (Lohner) and weights with the local time scale. On moth I the error fell by a factor of about 10^12.
- Slow: the product routine. Pair lists and a separate routine for the time series made it 4 to 5 times faster, with identical results.
- Failed: the bumblebee ran out of memory. Run alone, at degree 8.

**16:13 to 18:43, method B.** The errors of method A have a floor, too high for the twist of some orbits. So a second program from nothing: integers with 200 fractional bits, other variables, other error analysis, interval Newton for the orbit.
- Figure-eight: orbit enclosed to about 1e-62, coefficients to 3e-31, 50 seconds. They agree with method A far inside its error bounds.
- Failed: orbit 10, the composition of its 48 pieces lost too much (errors of 1e-12). A better composition gave 1e22, because its own rounding errors were amplified. With 800 bits in this step: 2.9e-22.
- The last orbit, the bumblebee, was ready at 18:43 (2,092 steps).

**16:46, an alarm.** The direct test of the map (50-digit integration) showed the same offset of 1.5e-10 at every point, close to the bound. The test had used an energy that differed by 1e-12 from that of the map. With the right energy the difference is 1e-21. At 18:03 the old log turned up again and was replaced by a fresh run.

**17:28 to 17:35, second program for the conditions** (C1) to (C12), written from the text, in interval arithmetic. It refused one rounded parameter and found one radius that the first program had treated too loosely; both corrected, both programs agree.

**17:52 to 18:06, what the radius means in the plane.** The first certified constant was 13.9 (numerical optimum 9.2) because the pieces of the phase were too wide; with 80 pieces 9.31. Result: 37,300 km and 7.4 m/s for three Suns.

**18:14 to 18:25, references** checked one by one. Two were wrong (one title, one paper quoted for something it does not contain) and were corrected.

**18:16 to 18:58, all orbits again** with the final normal form. An overestimate of the errors in it was removed: the bounds fell by a factor of 1,700, the values did not change. At 18:55 the ninth orbit was certified.

**18:58 to 19:20, reading as a referee,** then all checks again. First complete version.

## 28 December, evening: nudges in any direction

**21:23 to 23:32.** Seven variables: four of the section, three of the spin. The spin has multipliers 1, -1, -1, so the approximate integrals need a solvability condition at every order; it is met to rounding.
- The run at order 16 needs most of the memory and about 6 minutes; the table for the change of the integrals 8 minutes.
- Result: 1.68e-4 for every position and velocity in any direction, 1.652e10 laps.
- Checks: 50-digit integrations in space from random points; ten nudges followed for 1,000 laps with Newton's equations.
- Not done: a second program for this map.

## 29 December 2026: the last step in Lean

**9:45 to 10:17.** Lean 4.37.1 with Mathlib. The numbers are written into the file by a program. While stating the theorem it became clear that "laps are years" had used a time per lap that was not proved. The shortest time between two crossings is now certified as well (`src3d/step_time.py`), and the plane result is 178 instead of 180 billion years.

**14:27 to 14:40.** A second AI instance that had not seen how the file was made reviewed it. It found no error in the logic, but one definition weaker than the text of the theorem (the frame of the centre of mass) and assumptions that the text did not name. Both corrected. Then the second proof checker (nanoda 0.4.31): 33,635 declarations in the final file, no error. Twelve altered versions are rejected by Lean.

## 30 December 2026: one body moved, and the submission

**10:18 to 10:47.** Corollary 17: only one body is moved. 5.97e-4 (89,300 km for three Suns), 4.13e10 laps. An independent numerical search for the worst direction finds 2.478, 1.948, 1.272 where the certified constants are 2.51, 1.975, 1.28.

**12:10 to 12:35, everything read again before submitting.**
- The whole paper line by line, with all constants of the proof derived again by hand. No error in the argument. In a few places the text now says more exactly at which cut-off a bound is taken. No number changed.
- Every cited source opened (the paper itself, its page or its abstract). Some statements about earlier work were made more exact, some references were added, and two that could not be opened were removed.
- New comparison with the intervals of Kapela and Simó (2017): rotation numbers, twist, determinant, energy. All our values are inside (`check/published.py`).

**12:35 onwards, this repository.** Three starting files had been made by scripts that were not kept (`section_eight.npz`, `frame3d.npz`, `G_n20.npz`). They now have programs (`src/section.py`, `src3d/frame.py`, `src/eightmap.py`), and these reproduce the stored numbers. Then the checks in a fresh copy (`check_output.txt`).

**12:45 to 13:32, everything for the figure-eight and one other orbit again from scratch** (`python check_all.py again eight space m97_80`). The first attempt showed mistakes in the instructions, not in the results. The list of commands had the map in seven variables without its step target `1e-25`, and the planar maps of method A with double-double sums up to degree 5 instead of 6. The program `orb.py` was missing. `sweep.py` stopped with an error in its last printed line, after its results had been saved. With the corrected instructions:

| program | time | compared with the stored result |
|---|---|---|
| `eightmap.py 20 48 1e-29 7` | 583 s | coefficients agree to 1.8e-23, within the error bounds; new error bounds 0.97 to 1.67 times the stored ones |
| `orbits.py 10 eight` | 20 s | agrees to 9.4e-28 |
| `maprun.py 10 12 6 eight:6` | 89 s | coefficients agree to 1.5e-27; the same error bounds |
| `jets.py 11 eight` | 53 s | coefficients agree to 2.0e-28; new error bounds 0.90 to 1.04 times the stored ones |
| `certify.py G 20 20 8`, `eight 12 12 8` | 118 s | coefficients agree to 8.2e-34 |
| `laps.py G 20 20 8`, `sweep.py 8` | 18 s | numbers of laps 1.000 to 1.031 times the stored ones |
| `final.py`, `combine.py` | 1 s | the same r_max, c and C |
| `physical.py 2.5e-4 2.8e-3 8`, `lean_numbers_plane.py 8` | 42 s | identical |
| `map3.py 16 8 9 9 30 1e-25` | 307 s | coefficients agree to 3.4e-21; the same error bounds |
| `final3.py J`, `main`, `laps` | 568 s | numbers of laps larger by at most 3 parts in a million |
| `phys3.py in`, `out`, `one3.py in`, `step_time.py` | 62 s | identical |
| `lean_numbers.py`, `lean_numbers_one.py` | 24 s | numbers of laps larger by at most 2 parts in 100,000 |
| orbit m97_80: `orbits`, `maprun`, `jets`, `certify`, `laps`, `final`, `combine` | 331 s | the same r_max, c and C; numbers of laps smaller by at most 5 parts in a million, or larger |

Two programs were changed on 28 December after some of the stored maps had been made. That is why some error bounds differ. The multiplication routine of method A was rewritten at 15:45, after the map of degree 20. The new routine adds more products for each coefficient, so its allowance for rounding is larger (degrees 11 to 20). The composition step of method B was improved at 17:36, after the maps of the figure-eight, moth1, moth2, m97_80 and m31_16. The old and the new bounds are both valid. The certified numbers of laps from the new data are never smaller than the stored ones by more than 5 parts in a million. When the paper's tables are made from the new data, all numbers in the text and five of the seven tables come out unchanged; in Table 1 three lower bounds would be up to 3 per cent larger, and in the table of the comparison of the two methods some error sizes change. The paper keeps the stored ones.
