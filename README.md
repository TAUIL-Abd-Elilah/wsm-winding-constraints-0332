# WSM winding constraints for the spiral fitter (PHerc0332)

This repository turns the output of the team's **winding surface model** (WSM, `scrollprize/winding_surface_model`,
code in villa #2922) into **ray winding constraints** that villa's spiral fitter (`fit_spiral.py`) reads. The output
uses the ray-store format of windcon's winding-inference store (`winding_inference_crossings`, format 1). It was
built and tested on PHerc0332.

On Discord (9-10 Dec) the team said WSM phase can be used directly for relative winding constraints. When this was
written (11 Dec) I found no public code that does it. This repository does it, with the rules fixed before any
result, and a registered fit test on the team's own 0332 benchmark.

## Status, 14 Dec 2026: done. Registered verdict NOT PROMOTED

| Step | State |
|---|---|
| WSM inference over the 0332 band (7,617 cubes) | done, 1 h 41 min on one RTX 3090 |
| Constraint store + sanity gate G-wsm | done, **PASS** (numbers below) |
| Repro gate: annotation-free fit with windcon's rays, seed 1, f025 >= 55.0 % | **PASS**, 57.76 % |
| Registered fit test: WSM rays against windcon's rays, annotation-free, 2 seeds, the team's `promote.py` | **FAIL: NOT PROMOTED** (f025 -7.4 points) |

The bars for the fit test were written before anything ran: see [PREREG.md](PREREG.md). In short:
- **Repro gate first:** the annotation-free fit with windcon's rays must reach f025 >= 55.0 % on seed 1. windcon
  reports 56.70-56.88 %.
- **Pass:** `promote.py` reports PROMOTE for WSM against windcon's rays, on both seeds. Anything else is reported as a
  fail.

## Results (14 Dec)

Eight fits: two arms x two seeds x two stages (10k, then 25k steps from the 10k checkpoint), each followed by a
0-step held pass that scores the 600 held-out patches (597 found). All ran once; nothing was tuned. Raw lines:
`results/tscore_lines.txt`.

| arm | seed | stage | f025 | f05 | held patches | held fibre off | jumps / 1k |
|---|---|---|---|---|---|---|---|
| windcon rays (RAY) | 1 | 10k | 56.91 | 84.64 | 82.78 | 92.49 | |
| windcon rays (RAY) | 1 | 25k | **57.76** | 84.87 | 82.47 | 92.24 | 0.756 |
| windcon rays (RAY) | 2 | 10k | 56.84 | 84.55 | 83.02 | 92.42 | |
| windcon rays (RAY) | 2 | 25k | **57.70** | 84.81 | 83.20 | 92.06 | 0.815 |
| WSM rays (this repo) | 1 | 10k | 49.93 | 80.67 | 79.22 | 93.03 | |
| WSM rays (this repo) | 1 | 25k | **50.28** | 80.74 | 79.43 | 93.16 | 0.289 |
| WSM rays (this repo) | 2 | 10k | 50.10 | 80.57 | 79.57 | 92.93 | |
| WSM rays (this repo) | 2 | 25k | **50.39** | 80.78 | 79.49 | 93.07 | 0.355 |

**The registered call.** `promote.py` (WSM against RAY, both seeds at 25k; `results/promote_WSM_vs_RAY.txt`):
- f025 -7.48 and -7.31 points per seed, mean -7.40, CI90 [-10.6, -4.8], negative in every block split.
- Held patches -3.37 points, CI90 [-4.9, -1.8].
- Held fibre off +0.97 points, CI90 [-7.2, +9.8]. The mean hides two large, opposite fibres: one goes from about
  13 % to 98 % on-sheet (+84) and another from 87 % to 11 % (-75).
- **Verdict: NOT PROMOTED.** Decoded as written here, WSM phase gives worse winding constraints for this fit than
  windcon's rays.

**Also reported: slice-line winding jumps.** This was registered only as a number to report, with no bar.
`scripts/jumps_paired_b2.py` uses B1's paired-line method; output in `results/jumps_WSM_vs_RAY.txt`.

| seed | jumps WSM vs RAY | lines down / up / same | CI90 of the total difference |
|---|---|---|---|
| 1 | 44 vs 115 | 28 / 7 / 16 | [-103, -42] |
| 2 | 54 vs 124 | 25 / 10 / 16 | [-106, -37] |

With WSM rays the fit switches sheets along a traced line about 60 % less often, on both seeds. It still places
fewer line points within a quarter winding of the truth.

One reading fits both results, though it is not tested: WSM's steps are locally consistent but the count drifts.
Possible causes are 0-steps that merge real neighbouring sheets (14 % of steps) or rays split at cube edges (6,238).
Either would give smooth, low-jump surfaces that sit at the wrong winding. Testing that would mean changing the
decoding rules, which would be a new registered run.

### Follow-up, 14 Dec: where the count goes wrong (would a global alignment help?)

sean asked on Discord whether the steps are only cube-relative or aligned globally. They are cube-relative only. So
before building a global alignment (stitch the cubes' phases across their overlaps, then read steps), I checked
whether it could fix what goes wrong. Rule written before the numbers: build it only if at least half of the
disagreements with windcon are ones a global solve could flip; stop if under a quarter.

`scripts/diagnostics/err_source_b2.py` (CPU, 3.5 min) re-runs the decoder exactly (it reproduces the store's counts:
2,079,886 raw crossings, 277,249 same-sheet drops, 6,238 splits) and, for each pair of neighbouring crossings, reads
the step in the home cube, in every other cube that holds both crossings, and from windcon's levels on the same ray.
Windcon is the reference here, not the truth. Result in `results/err_source_b2.json`:

| | pairs |
|---|---|
| pairs compared (windcon step defined) | 1,318,806 |
| WSM step = windcon step | 861,706 |
| WSM step differs from windcon | 454,466 (34.5 %) |
| ...the other cubes' majority gives windcon's step (a global solve could flip these) | 43,837 |
| ...the other cubes agree with the home cube | 184,264 |
| ...no other cube holds both crossings | 219,665 |
| rays split at cube edges | 6,238 |

Fixable by alignment: 50,075 of 460,704 (11 %), so **stop**: a global alignment would not close the gap. The main
pattern is that WSM counts fewer windings than windcon: 248,127 pairs where WSM reads 1 and windcon 2, and 153,910
where WSM reads 0 (drops a crossing as the same sheet) and windcon 1. Only 28,149 zero-steps match a windcon 0. Even
if every 1-vs-2 case were an artefact of interpolating windcon's levels, the fixable share stays under 25 %. Both
patterns come from the phase difference itself (the step is read from phase, not from counting peaks): inside one
cube, WSM's phase puts fewer windings between two crossings than windcon's levels do. So the difference is in the
phase field within a cube, not in how cubes line up, and neither a global solve nor a different peak threshold would
remove it. Which of the two counts is right is not tested here: windcon is the reference, not the truth (its arm
scored better on the traced lines, f025 57.7 vs 50.3). That needs the steps checked against the traced lines.

## How a WSM crossing is made

The rays are windcon's (same origin, same step, same 230-voxel core cut). Only the crossings and their winding
levels are recomputed, from WSM:

1. WSM runs on 192³ cubes of the 0332 masked scan, level 2 (9.596 µm). The cubes sit on a 144-voxel grid with a
   24-voxel margin. Each ray sample reads `band_p` from the cube whose inner box holds it.
2. A crossing is a local maximum of `band_p` >= 0.5, at least 4 samples from a stronger kept maximum. Its position
   along the ray is refined by a parabola.
3. WSM phase is relative inside one cube. So the step between two neighbouring crossings is
   `|round(phase(b) - phase(a))|`, with **both** phases read in the one cube that holds their midpoint.
   - A step of 0 means the same sheet, so the later crossing is dropped.
   - If no single cube holds the pair, the ray is split there.
   - Levels are the running sum of the steps, starting at 0.
4. Rays with fewer than 2 crossings are dropped. Crossings within 230 voxels of the umbilicus are dropped, as in
   windcon's filter.

None of these numbers were changed after looking at a fit or a line score.

## Numbers (`results/gate_wsm.json`)

| | |
|---|---|
| Band rays re-decoded (mid z 1500-4800; the 51 hand-traced slice lines lie in z 1900-4400) | 112,465 |
| WSM crossings kept / windcon crossings on the same rays | 1,733,321 / 1,705,915 (share 1.016; gate bar 0.50) |
| Steps between neighbouring crossings: 0 / 1 / 2+ | 14.1 % / 83.2 % / 2.7 % |
| Rays split for a phase pair no cube could hold | 6,238 |
| WSM crossings within 2 voxels of a windcon crossing | 24.4 % |

**Read the last row carefully.** At a sheet spacing of 14-17 voxels, chance agreement is about 29 %. So WSM and
windcon put their crossings in different places. On four test cubes, WSM's peaks follow the CT: the correlation
between band and CT is 0.57, and the CT goes from about 62 in the gaps to about 124 at the peaks. windcon's crossings
peak on the CT only weakly. That still does not show which store counts windings correctly. The fit test decides.

## The store

Release asset `store_wsm_core230.tar`, about 31 MB: 249,937 rays and 3,462,267 crossings.

- It is a **hybrid**. Band rays carry WSM crossings; all other rays keep windcon's, unchanged. The whole-scroll CT is
  about 38 GB of stored chunks, more than the local disk held. The band covers every line the benchmark scores.
- `manifest.json` keeps windcon's provenance fields (`model_checkpoint`, `seed_checkpoint`, …) for the rays it did
  not change. The `wsm_*` fields describe the replacement, including the WSM checkpoint's SHA256 and the gate numbers.
- To use it in a fit, give it to `fit_spiral.py` the same way as windcon's store. `scripts/run_b2.py` writes the exact
  inputs and overrides: windcon's ray keys, and `track_inner_exclusion_radius` 230.

## Pipeline

The scripts are published exactly as run (line endings normalised to LF), with one exception: a local path in `run_b2.py`. Paths are constants at
the top of each script; edit them for your machine.

1. `scripts/prep.py`: which band rays, WSM cubes and CT chunks are needed (`plan.npz`).
2. `scripts/dl_ct.py`: stream those chunks of the public 0332 scan from the open-data bucket, with a rolling cap.
3. `scripts/infer_wsm.py`: run WSM on each cube and record `band_p` and phase at every ray sample (GPU, bf16, EMA
   weights, memory fraction 0.8). `--test N` times N cubes.
4. `scripts/build_store.py gate` / `write`: the rules above, the gate, then the store. It refuses to overwrite.
   `scripts/post_infer.py` runs it after the inference.
5. `scripts/run_b2.py`: the registered fits and `promote.py`. It needs the fitter build from
   [b1-rays-0332](https://github.com/TAUIL-Abd-Elilah/b1-rays-0332).

Diagnostics used on the test cubes are in `scripts/diagnostics/` (`align*.py`).

Needs:
- villa main f182f60bd, for `neural_tracing/winding_models/atlas_surface`. Only the model is imported; its package
  `__init__` is skipped.
- The WSM checkpoint `atlas_joint_192_v4_step9000.pt`, 1.95 GB.
- windcon's public store, release `annotation-free-0332`, `store_core230`.
- The 0332 umbilicus.

Cost here: 0.95 s per cube and 11.6 GiB peak on an RTX 3090, about 17 GB of CT streamed.

## Limits

- One scroll, and the band only (hybrid store).
- Phase is relative inside a cube, so a step is only read when both crossings fit in one cube. Longer gaps split the
  ray.
- 14 % of steps are 0, so those crossings are dropped as the same sheet. If WSM merges real neighbouring sheets, this
  under-counts windings.
- No parameter was tuned. That is deliberate, and it also means nothing here is optimised.

## Credits

- The winding surface model and its code: the Vesuvius Challenge team (`scrollprize/winding_surface_model`, villa
  #2922).
- Rays, store format, the core filter and `third_party/windcon/build_store.py`: windcon by Pray Apostel
  (github.com/praysimanjuntak/windcon, MIT; licence in `third_party/windcon/LICENSE`).
- Related: SirProdigle/windings (ray sheet-count constraints on 0332) and my
  [b1-rays-0332](https://github.com/TAUIL-Abd-Elilah/b1-rays-0332) (windcon's rays on top of the annotated base: not
  promoted).
- CT: the public PHerc0332 scan, Vesuvius Challenge open data. Derived data follows the Vesuvius Challenge data terms.

Licence: MIT, for the code here (see LICENSE).

Developed with AI assistance (Claude Code).
