# Record of the AI session

These excerpts show how the results of the paper were found (problem PC-14359). They come from one Claude Code session with the model Claude Opus 5.6, 28 to 30 December 2026, directed by Luciano Lilloy.

- `session.jsonl`: 1,386 events in time order, one JSON object per line, with the original UTC times (format `pc-trace/1`)
- `manifest.json`: what was left out or replaced, and the SHA-256 of the original files

## Where to look

The numbers are the `seq` of the events.

### How the exponential bound was found (Theorems 1 to 3)

| Step | `seq` | Time (UTC) |
|---|---|---|
| First look: a plain simulation of a nudged figure-eight, before any theory | 9-11 | 28 Dec 14:09 |
| Normal form of the return map. The twist determinant agrees with the published value, and both isotropic directions have a non-zero cubic term | 21-22 | 28 Dec 14:28 |
| First plan for the two parts of the proof | 28 | 28 Dec 14:37 |
| First certified lap numbers, with maps of order 14 and then of order 20 | 70-71, 83-84 | 28 Dec 15:00 |
| A proof strategy for all small radii that needs no assumption on the rotation numbers; first version with the exponents 2/7 (definite twist) and 2/9 (indefinite) | 87, 96 | 28 Dec 15:13 |
| The constants show where the argument can be sharper; second version with the exponents 2/3 (definite) and 1/3 (indefinite) | 112, 157, 177 | 28 Dec 15:34 |
| Exponent 2/3 also for indefinite twist, so for the figure-eight, and its certified constants | 246, 255, 259 | 28 Dec 16:30 |
| First written version of the proof, and corrections found while reading it again | 362, 365, 430, 712, 724 | 28 Dec 17:22 |
| All nine orbits certified | 693 | 28 Dec 18:55 |

### Nudges in any direction (Theorem 4)

| Step | `seq` | Time (UTC) |
|---|---|---|
| Numerical pilot in seven variables; the solvability condition that first failed at order 5 | 639, 649, 652 | 28 Dec 18:42 |
| Rigorous map, approximate integrals and drift bound | 830, 849, 883 | 28 Dec 21:38 |
| Certified lap numbers | 963, 993-995 | 28 Dec 22:43 |
| The section of the paper | 1036 | 28 Dec 23:32 |

### Mistakes and dead ends

| Step | `seq` | Time (UTC) |
|---|---|---|
| A step-size search that never ended | 49-51 | 28 Dec 14:52 |
| Errors growing out of control near a close approach; cured with orthogonal error frames | 129-132 | 28 Dec 15:41 |
| A constant offset in a check: the test used the wrong energy, not the proof | 288-289 | 28 Dec 16:46 |
| Too few digits when the pieces of a map are put together | 395, 418, 449 | 28 Dec 17:33 |
| A sentence about the literature that did not hold when compared with the source | 769, 786 | 28 Dec 19:17 |
| The independent check of the seven-variable map failed twice, because of the check | 910-914 | 28 Dec 22:18 |
| One altered version of the Lean file was accepted: that bound has room to spare | 1214, 1217 | 29 Dec 14:32 |

### The last step in Lean

| Step | `seq` | Time (UTC) |
|---|---|---|
| First version, and the complete file | 1098, 1139, 1147 | 29 Dec 10:03 |
| A second AI instance reviews the file: brief and report | 1174, 1177 | 29 Dec 10:27 |
| Corrections after the review | 1191, 1200, 1223 | 29 Dec 14:29 |
| A second proof checker (nanoda), and altered versions that must be rejected | 1206-1209, 1226 | 29 Dec 14:30 |

### Only one body is moved (Corollary 17)

| Step | `seq` | Time (UTC) |
|---|---|---|
| Certified constants, lap number and the theorem in Lean | 1245, 1264, 1267-1269 | 30 Dec 10:18 |

### Literature and checks

| Step | `seq` | Time (UTC) |
|---|---|---|
| Searches for earlier work: before the start, for the reference list, and on the exponent | 3, 323, 526, 611, 765 | 28 Dec 14:09 |
| Separate program for the conditions of the proof | 373, 391 | 28 Dec 17:27 |
| The maps against direct integration with 50 digits | 284, 293, 996 | 28 Dec 16:43 |
| One million laps from the certified nudge; 1,000 laps after ten nudges | 587, 754, 999 | 28 Dec 18:30 |
| Comparison with the intervals of Kapela and Simó (2017): a misreading first, then all values inside | 1304-1309 | 30 Dec 12:29 |
| Everything repeated from the start, with the differences found on the way | 1312, 1346, 1360, 1366 | 30 Dec 12:35 |
| All 14 checks in a fresh copy of the repository | 1379-1380 | 30 Dec 13:38 |

## What is not here

- 1832 of the 2398 tool calls that the session made until 30 December 2026, 13:45 UTC: work on the text, the figures and the pages, publication, other questions that ran in between, functions of the app, looks at the laptop itself. Inside each part a note marks the place, the number of steps and the reason.
- The user's messages. At three places a short remark in brackets says what was asked. They contain no mathematics: the user chose the problem with the model, decided about the next steps, and asked for the check in Lean and for the case in which one body is moved.
- The model's internal reasoning. The original file holds hardly any of it in readable form. The model's messages, all commands of the chosen steps and seven technical summaries that it wrote during the work are included.
- Parts of the seven automatic summaries that do not concern the mathematics; all other automatic summaries.
- Long outputs are shortened to about 3,000 characters (500 where the model read its own files again); the place is marked in the text.
- Text of web pages and of papers by other people. Titles and links are kept.
- In 12 commands, a part that concerns something else is replaced by [...].
- The steps of the second instance that reviewed the Lean file (70 commands). Its brief and its report are included.
- Replaced: folder names of the laptop (`<project>`, `<scratch>`, `<home>`, `<notes>`, `<tasks>`, `<python>`, `<programs>`), its user name and email addresses.

The original files are kept.
