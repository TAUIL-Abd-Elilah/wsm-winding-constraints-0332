"""B2 store (CPU): crossings and levels of the band rays from the WSM samples (samples/slab_*.npz), rules as
registered in D:/WindInf/NOTES.md (B2, 11 Dec), then the hybrid store: windcon's store_core230 with the band rays'
crossings replaced. Uses windcon's load_store / save_store (build_store.py, MIT) and its core filter rule.

  build_store.py gate     G-wsm numbers only (no store written)
  build_store.py write    gate numbers + the store C:/WindInf/wsm/store_wsm_core230 (refuses to overwrite)

Rules (fixed 11 Dec, before any fit):
  band_p per sample from its home cube; crossing = local max of band_p >= 0.5, at least 4 samples from a stronger
  kept max, subvoxel t by a parabola; step between consecutive crossings = |round(phase(b) - phase(a))| with both
  phases from the home cube of their midpoint (sample nearest each crossing); step 0 -> the later crossing dropped;
  no phase pair in that cube -> the ray splits there; levels = cumulative steps from 0; < 2 crossings -> dropped;
  crossings within 230 voxels of the axis dropped (windcon's axis_distance); a ray whose kept crossings are not one
  run is split at the core.
"""
import glob, hashlib, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, 'D:/WindInf/b1_scripts')
import importlib.util
spec = importlib.util.spec_from_file_location('build_store_wc', 'D:/WindInf/b1_scripts/windcon_build_store.py')
wc = importlib.util.module_from_spec(spec); spec.loader.exec_module(wc)

W = 'C:/WindInf/wsm/'
CORE = 'C:/WindInf/b1/data/rays/PHerc0332_whole_scroll_ray_store/store_core230'
UMB = 'C:/WindInf/b1/score_dl/umbilicus/umbilicus.json'
NT, INNER, MARGIN, SIDE = 384, 144, 24, 192
THR, NMS, RADIUS = 0.5, 4, 230.0
OUTDIR = Path(W + 'store_wsm_core230')


def home_key(z, y, x):
    return (np.floor(z / INNER).astype(np.int64) * 1000000 + np.floor(y / INNER).astype(np.int64) * 1000
            + np.floor(x / INNER).astype(np.int64))


def load_samples(nb):
    pid, cube, band, phase = [], [], [], []
    for f in sorted(glob.glob(W + 'samples/slab_*.npz')):
        d = np.load(f)
        pid.append(d['pid']); cube.append(d['cube'].astype(np.int64)); band.append(d['band']); phase.append(d['phase'])
    pid = np.concatenate(pid); cube = np.concatenate(cube); band = np.concatenate(band).astype(np.float32)
    phase = np.concatenate(phase)
    order = np.lexsort((cube, pid))
    return pid[order], cube[order], band[order], phase[order]


def axis_fn():
    pts = sorted(json.loads(Path(UMB).read_text())['control_points'], key=lambda q: q['z'])
    az, ay, ax = (np.array([q[n] for q in pts], np.float64) for n in 'zyx')
    return lambda p: np.hypot(p[..., 1] - np.interp(p[..., 0], az, ay), p[..., 2] - np.interp(p[..., 0], az, ax))


def main(mode):
    rays, man = wc.load_store(Path(CORE))
    plan = np.load(W + 'plan.npz'); band_ids = plan['band']
    o = rays['ray_origin_zyx'].astype(np.float64); st = rays['ray_step_zyx'].astype(np.float64)
    pid, cube, bandv, phase = load_samples(len(band_ids))
    print(f'{len(pid):,} sample records', flush=True)
    # per sample (pid): the record of its home cube
    r_of = pid // NT; t_of = pid % NT
    p_all = o[band_ids[r_of]] + t_of[:, None] * st[band_ids[r_of]]
    home = home_key(p_all[:, 0], p_all[:, 1], p_all[:, 2])
    is_home = cube == home
    hp, hb = pid[is_home], bandv[is_home]
    uniq = np.unique(hp)
    assert len(uniq) == len(hp), 'two home records for one sample'
    prof = np.full(len(band_ids) * NT, np.nan, np.float32); prof[hp] = hb
    prof = prof.reshape(len(band_ids), NT)
    # phase lookup: (pid, cube) -> phase
    key_pc = pid * 10**10 + cube
    korder = np.argsort(key_pc); ksorted = key_pc[korder]; ph_sorted = phase[korder]

    def phase_at(pids, cubes):
        k = pids * 10**10 + cubes
        i = np.searchsorted(ksorted, k)
        i = np.minimum(i, len(ksorted) - 1)
        ok = ksorted[i] == k
        out = np.full(len(k), np.nan, np.float32); out[ok] = ph_sorted[i[ok]]
        return out

    dist = axis_fn()
    new_o, new_s, new_sw, new_src, new_t, new_l, counts, new_r = [], [], [], [], [], [], [], []
    stat = dict(crossings_raw=0, dropped_same=0, splits_phase=0, splits_core=0, steps={}, core_dropped=0,
                rays_kept=0, rays_lost=0)
    for j, r in enumerate(band_ids):
        b = prof[j]
        v = np.where(np.isfinite(b), b, 0.0)
        lm = np.flatnonzero((v[1:-1] >= THR) & (v[1:-1] >= v[:-2]) & (v[1:-1] >= v[2:])) + 1
        kept = []
        for i in lm[np.argsort(-v[lm], kind='stable')]:
            if all(abs(i - k) >= NMS for k in kept):
                kept.append(i)
        kept.sort()
        if len(kept) < 2:
            stat['rays_lost'] += 1; continue
        ki = np.array(kept)
        den = v[ki - 1] - 2 * v[ki] + v[ki + 1]
        frac = np.where(den < 0, 0.5 * (v[ki - 1] - v[ki + 1]) / np.where(den < 0, den, -1), 0.0)
        tc = ki + np.clip(frac, -0.5, 0.5)
        stat['crossings_raw'] += len(tc)
        # steps
        pieces = []; cur_t = [tc[0]]; cur_l = [0]; a = 0
        for bi in range(1, len(tc)):
            ta, tb = tc[a], tc[bi]
            mid = o[r] + 0.5 * (ta + tb) * st[r]
            mk = int(home_key(mid[0], mid[1], mid[2]))
            pa, pb = int(round(ta)), int(round(tb))
            phs = phase_at(np.array([j * NT + pa, j * NT + pb]), np.array([mk, mk]))
            if not np.all(np.isfinite(phs)):
                stat['splits_phase'] += 1
                pieces.append((cur_t, cur_l)); cur_t = [tb]; cur_l = [0]; a = bi; continue
            s = int(abs(round(float(phs[1] - phs[0]))))
            stat['steps'][s] = stat['steps'].get(s, 0) + 1
            if s == 0:
                stat['dropped_same'] += 1; continue
            cur_t.append(tb); cur_l.append(cur_l[-1] + s); a = bi
        pieces.append((cur_t, cur_l))
        for pt, pl in pieces:
            pt = np.array(pt); pl = np.array(pl)
            xyz = o[r][None] + pt[:, None] * st[r][None]
            out = dist(xyz) >= RADIUS
            stat['core_dropped'] += int((~out).sum())
            # one run per piece: split at core gaps
            runs = np.split(np.arange(len(pt)), np.flatnonzero(np.diff(out.astype(int)) != 0) + 1)
            runs = [q for q in runs if out[q[0]]]
            if len(runs) > 1:
                stat['splits_core'] += len(runs) - 1
            for q in runs:
                if len(q) < 2:
                    continue
                new_o.append(rays['ray_origin_zyx'][r]); new_s.append(rays['ray_step_zyx'][r])
                new_sw.append(rays['seed_winding'][r]); new_src.append(rays['ray_source'][r])
                new_t.append(pt[q].astype(np.float32)); new_l.append((pl[q] - pl[q][0]).astype(np.int16))
                counts.append(len(q)); new_r.append(r); stat['rays_kept'] += 1
    # G-wsm numbers against windcon's crossings on the same rays
    off = np.r_[0, np.cumsum(rays['crossing_counts'])]
    wc_n = int(rays['crossing_counts'][band_ids].sum())
    wsm_n = int(sum(counts))
    near = 0
    for r, tt in zip(new_r, new_t):
        ref = rays['crossing_t'][off[r]:off[r + 1]]
        near += int((np.abs(tt[:, None] - ref[None, :]).min(axis=1) <= 2.0).sum())
    gate = dict(band_rays=len(band_ids), windcon_band_crossings=wc_n, wsm_crossings=wsm_n,
                share=round(wsm_n / max(wc_n, 1), 4), within_2vx_of_windcon=round(near / max(wsm_n, 1), 4),
                gate_pass=bool(wsm_n >= 0.5 * wc_n),
                **{k: v for k, v in stat.items() if k != 'steps'}, steps=dict(sorted(stat['steps'].items())))
    print(json.dumps(gate, indent=1))
    json.dump(gate, open(W + 'gate_wsm.json', 'w'), indent=1)
    if mode != 'write':
        return
    if OUTDIR.exists():
        raise SystemExit(f'{OUTDIR} exists')
    keep = np.ones(len(rays['crossing_counts']), bool); keep[band_ids] = False
    ki = np.flatnonzero(keep)
    pc = np.repeat(keep, rays['crossing_counts'])
    res = {
        'ray_origin_zyx': np.concatenate([rays['ray_origin_zyx'][ki], np.array(new_o, np.float32)]),
        'ray_step_zyx': np.concatenate([rays['ray_step_zyx'][ki], np.array(new_s, np.float32)]),
        'seed_winding': np.concatenate([rays['seed_winding'][ki], np.array(new_sw, rays['seed_winding'].dtype)]),
        'ray_source': np.concatenate([rays['ray_source'][ki], np.array(new_src, rays['ray_source'].dtype)]),
        'crossing_t': np.concatenate([rays['crossing_t'][pc], np.concatenate(new_t).astype(np.float32)]),
        'crossing_level': np.concatenate([rays['crossing_level'][pc], np.concatenate(new_l).astype(np.int16)]),
        'crossing_counts': np.concatenate([rays['crossing_counts'][ki], np.array(counts, rays['crossing_counts'].dtype)]),
    }
    record = {k: v for k, v in man.items() if k not in wc_SET}
    record |= {
        'producer': 'B2 build_store.py (TAUIL): windcon store_core230 with the band rays re-decoded by the team WSM',
        'wsm_of': CORE, 'wsm_source_fingerprint': man['fingerprint'],
        'wsm_checkpoint': 'scrollprize/winding_surface_model atlas_joint_192_v4_step9000.pt',
        'wsm_checkpoint_sha256': hashlib.sha256(open(W + 'atlas_joint_192_v4_step9000.pt', 'rb').read()).hexdigest(),
        'wsm_band_z_mid': [1500, 4800], 'wsm_band_rays_replaced': int(len(band_ids)),
        'wsm_rules': 'band_p>=0.5 local max, NMS 4, parabola; step=|round(dphase)| in midpoint home cube; core 230',
        'wsm_gate': gate,
    }
    partial = OUTDIR.with_name(OUTDIR.name + '.partial')
    import shutil; shutil.rmtree(partial, ignore_errors=True); partial.mkdir(parents=True)
    written = wc.save_store(partial, res, record)
    partial.rename(OUTDIR)
    print(f"written {OUTDIR}: {written['num_rays']:,} rays, {written['num_crossings']:,} crossings")


wc_SET = ("artifact_type", "format_version", "coordinate_order", "coordinate_space", "num_rays",
          "num_crossings", "shards", "fingerprint")


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'gate')
