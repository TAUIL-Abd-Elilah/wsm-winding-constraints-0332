# B2 pre-registration (copied from the project log)

Written 11 Dec 2026, about 16:30 MST, before any B2 fit, inference or store existed. Copied verbatim from the
project's append-only log. The three-line context paragraph under the heading was removed (the owner's go-ahead, an
internal file name, a Discord remark and a GitHub search note); no rule was changed. Paths are the author's machine.

## B2 (pre-registered 11 Dec 2026 ~16:30, before any B2 run): the team's winding surface model (WSM) as ray constraints
- Model: scrollprize/winding_surface_model `atlas_joint_192_v4_step9000.pt` (1,945,523,111 B; HF lastModified
  2026-12-09); code villa main f182f60bd `neural_tracing/winding_models/atlas_surface` (load_surface_model, EMA
  weights, encode_cube -> band_p, phase). Input: uint8 CT cube 192^3 of the 0332 masked scan level 2 (9.596 um), the
  volume windcon's store was built on (standardised per cube by the model itself).
- Setting: ANNOTATION-FREE, as windcon's recipe: FR20 settings with input_use_verified_patches, input_use_fibers,
  input_use_pcl_absolute / relative / same_winding all False; input_use_tracks True (normals, outer shell as FR20);
  track_inner_exclusion_radius 230 (FR20 has it); + windcon's RAY_KEYS (as B1). Two stages (Va 10k, Vb 15k), seeds 1
  and 2, B1's build (villa 20d3626e9, same patches, torch fix, 0.8 GPU cap).
- Arms:
  - RAY: windcon store_core230 as published (B1's file).
  - WSM: the SAME rays (origin, step) and the same core-230 cut; crossings and levels recomputed from WSM:
    1. per ray sample t = 0, 1, ... (as the store's step), within the scan; band_p and phase read from the cube whose
       inner region (margin 24 of 192) holds the sample (cubes on a 144-voxel grid);
    2. crossing = local max of band_p >= 0.5, at least 4 samples from a stronger kept max; subvoxel t by parabola;
    3. level step between consecutive crossings = |round(phase(b) - phase(a))|, both phases read in ONE cube (the
       home cube of their midpoint); step 0 -> the later crossing is dropped (same sheet); a gap the cube cannot
       hold -> the ray is split there; levels = cumulative steps, first crossing 0;
    4. rays with < 2 crossings dropped; crossings within 230 of the umbilicus dropped (windcon's filter, same radius).
    These numbers are fixed now and are NOT changed after looking at any fit or line score.
  - Coverage: whole scroll if the CT stream allows it; otherwise rays whose mid z lies in 1500-4800 (the 51 lines lie
    in z 1900-4400) get WSM crossings and all other rays keep windcon's (hybrid). Chosen BEFORE any B2 fit runs and
    written here.
- Sanity gate G-wsm (before fits, not tuned): the WSM store must keep >= 50 % as many crossings as windcon's on the
  same rays; report the share of WSM crossings within 2 voxels of a windcon crossing and the step histogram.
- Repro gate (judged first): RAY two-stage f025 >= 55.0 % on seed 1 (windcon: 56.70-56.88 % on villa main). If not,
  stop: the annotation-free fit does not reproduce here and WSM is not judged.
- PASS = the team's promote.py reports PROMOTE for WSM against RAY (both seeds), as in B1. Also reported: f05, held
  patches, held fibre off, jumps per 1,000 line points. Anything else is FAIL, reported plainly.
- Each fit runs once; no tuning on the 51 lines. Kill rule: no WSM store by 20 Dec 23:59 -> stop, report.
- GPU: through D:/VesuviusCTCache/gpuq/queue.txt only, behind First Letters jobs; memory cap on every job.
- Disk: C: 16.7 GB free at start; CT is streamed (rolling cache), never stored whole.
