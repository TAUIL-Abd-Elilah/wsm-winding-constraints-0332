"""B2 error-source check (CPU). Bar: D:/WindInf/NOTES.md, 14 Dec ~20:30 (written before any number).

Re-runs build_store.py's decoding of the band rays exactly (same rules, same order) and, for every consecutive
crossing pair the decoder compared, records:
  home   step read in the midpoint's home cube (what the store used), or split
  others steps read in every other cube that has phase at both crossings
  ref    windcon's step on the same ray: |round(L(tb) - L(ta))|, L = windcon level interpolated linearly in t
         (undefined outside windcon's first..last crossing on that ray)
Streams the samples in blocks of rays (RAM is shared with other jobs). Must reproduce gate_wsm.json first.

  python err_source_b2.py [n_blocks]
"""
import glob, json, sys, threading, time, os
from pathlib import Path
import numpy as np
import importlib.util

spec = importlib.util.spec_from_file_location('build_store_wc', 'D:/WindInf/b1_scripts/windcon_build_store.py')
wc = importlib.util.module_from_spec(spec); spec.loader.exec_module(wc)

W = 'C:/WindInf/wsm/'
CORE = 'C:/WindInf/b1/data/rays/PHerc0332_whole_scroll_ray_store/store_core230'
OUT = Path('D:/WindInf/b2_scripts/err_source_b2.json')
NT, INNER = 384, 144
THR, NMS = 0.5, 4
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 8
MIN_FREE_GB = 1.5

try:
    import psutil

    def guard():
        while True:
            if psutil.virtual_memory().available < MIN_FREE_GB * 2**30:
                print(f'ABORT: available RAM below {MIN_FREE_GB} GiB', flush=True); os._exit(3)
            time.sleep(1)
    threading.Thread(target=guard, daemon=True).start()
except ImportError:
    print('psutil missing: no RAM guard', flush=True)


def home_key(z, y, x):
    return (np.floor(z / INNER).astype(np.int64) * 1000000 + np.floor(y / INNER).astype(np.int64) * 1000
            + np.floor(x / INNER).astype(np.int64))


def main():
    t0 = time.time()
    rays, man = wc.load_store(Path(CORE))
    band_ids = np.load(W + 'plan.npz')['band']
    o = rays['ray_origin_zyx'].astype(np.float64); st = rays['ray_step_zyx'].astype(np.float64)
    off = np.r_[0, np.cumsum(rays['crossing_counts'])]
    files = sorted(glob.glob(W + 'samples/slab_*.npz'))
    nr = len(band_ids)
    edges = np.linspace(0, nr, NB + 1).astype(int)

    stat = dict(crossings_raw=0, dropped_same=0, splits_phase=0, rays_lost=0)
    # per pair: home step (-1 = split), ref step (-1 = undefined), n_others, n_others_eq_ref, n_others_eq_home,
    # others_majority (-1 none / no strict majority)
    rows = []
    for b in range(NB):
        j0, j1 = edges[b], edges[b + 1]
        P, C, B, F = [], [], [], []
        for f in files:
            d = np.load(f)
            pid = d['pid']; m = (pid >= j0 * NT) & (pid < j1 * NT)
            if m.any():
                P.append(pid[m]); C.append(d['cube'][m].astype(np.int64)); B.append(d['band'][m].astype(np.float32))
                F.append(d['phase'][m])
            del d, pid, m
        pid = np.concatenate(P); cube = np.concatenate(C); band = np.concatenate(B); phase = np.concatenate(F)
        del P, C, B, F
        order = np.lexsort((cube, pid))
        pid, cube, band, phase = pid[order], cube[order], band[order], phase[order]
        del order
        bounds = np.searchsorted(pid, np.arange(j0 * NT, j1 * NT + 1))  # per sample start
        for j in range(j0, j1):
            r = band_ids[j]
            lo = (j - j0) * NT
            s_of = bounds[lo:lo + NT + 1]
            # home band profile
            tt = np.arange(NT)
            p_all = o[r][None] + tt[:, None] * st[r][None]
            hk = home_key(p_all[:, 0], p_all[:, 1], p_all[:, 2])
            prof = np.full(NT, np.nan, np.float32)
            a0, e0 = s_of[0], s_of[NT]
            rec_t = pid[a0:e0] - j * NT
            mh = cube[a0:e0] == hk[rec_t]
            assert len(np.unique(rec_t[mh])) == int(mh.sum()), 'two home records for one sample'
            prof[rec_t[mh]] = band[a0:e0][mh]
            v = np.where(np.isfinite(prof), prof, 0.0)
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
            wt = rays['crossing_t'][off[r]:off[r + 1]].astype(np.float64)
            wl = rays['crossing_level'][off[r]:off[r + 1]].astype(np.float64)
            so = np.argsort(wt); wt, wl = wt[so], wl[so]

            def ref_step(ta, tb):
                if len(wt) < 2 or ta < wt[0] or tb > wt[-1]:
                    return -1
                return int(abs(round(float(np.interp(tb, wt, wl) - np.interp(ta, wt, wl)))))

            def cubes_at(t):
                a, e = s_of[t], s_of[t + 1]
                return cube[a:e], phase[a:e]

            a = 0
            for bi in range(1, len(tc)):
                ta, tb = tc[a], tc[bi]
                mid = o[r] + 0.5 * (ta + tb) * st[r]
                mk = int(home_key(mid[0], mid[1], mid[2]))
                pa, pb = int(round(ta)), int(round(tb))
                ca, fa = cubes_at(pa); cb, fb = cubes_at(pb)
                common, ia, ib = np.intersect1d(ca, cb, assume_unique=True, return_indices=True)
                steps = np.array([int(abs(round(float(x)))) for x in (fb[ib] - fa[ia])], dtype=int)
                hm = common == mk
                ref = ref_step(ta, tb)
                if not hm.any():
                    stat['splits_phase'] += 1
                    oth = steps
                    rows.append((-1, ref, len(oth), int((oth == ref).sum()) if ref >= 0 else 0, 0, maj(oth)))
                    a = bi
                    continue
                s = int(steps[hm][0])
                oth = steps[~hm]
                rows.append((s, ref, len(oth), int((oth == ref).sum()) if ref >= 0 else 0, int((oth == s).sum()),
                             maj(oth)))
                if s == 0:
                    stat['dropped_same'] += 1
                    continue
                a = bi
        del pid, cube, band, phase, bounds
        print(f'block {b + 1}/{NB} rays {j0}-{j1} pairs {len(rows):,} {time.time() - t0:.0f}s', flush=True)

    R = np.array(rows, np.int64)
    gate = json.load(open(W + 'gate_wsm.json'))
    repro = {k: (stat[k], gate[k]) for k in stat}
    print('REPRO (ours, gate):', repro, flush=True)
    ok_repro = all(x == y for x, y in repro.values())
    home, ref, n_oth, n_eq_ref, n_eq_home, mj = R.T
    split = home < 0
    defined = ref >= 0
    nonsplit = ~split
    dis = nonsplit & defined & (home != ref)
    agree = nonsplit & defined & (home == ref)
    fixable = dis & (n_oth > 0) & (mj == ref)
    sys_wrong = dis & (n_oth > 0) & (mj == home)
    no_other = dis & (n_oth == 0)
    D = int(dis.sum()) + int(split.sum())
    A = int(fixable.sum()) + int(split.sum())
    total = len(R)
    res = dict(
        reproduces_gate=ok_repro, repro=repro, pairs=total, splits=int(split.sum()),
        ref_defined=int(defined.sum()), agree=int(agree.sum()), disagree=int(dis.sum()),
        disagree_share_of_defined=round(float(dis.sum() / max((nonsplit & defined).sum(), 1)), 4),
        pairs_with_other_cube=int((nonsplit & (n_oth > 0)).sum()),
        disagree_fixable_by_majority=int(fixable.sum()), disagree_others_majority_same_as_home=int(sys_wrong.sum()),
        disagree_no_other_cube=int(no_other.sum()),
        disagree_other_mixed=int((dis & (n_oth > 0) & (mj != ref) & (mj != home)).sum()),
        zero_step=dict(total=int((home == 0).sum()), ref0=int(((home == 0) & (ref == 0)).sum()),
                       ref_ge1=int(((home == 0) & (ref >= 1)).sum()), ref_undef=int(((home == 0) & (ref < 0)).sum())),
        nonzero_disagree=int((dis & (home > 0)).sum()),
        confusion={f'{h}->{q}': int(((home == h) & (ref == q)).sum()) for h in range(0, 4) for q in range(0, 4)},
        D=D, A=A, A_over_D=round(A / max(D, 1), 4), A_share_of_pairs=round(A / max(total, 1), 4),
    )
    res['verdict'] = ('NO VERDICT: decoder not reproduced' if not ok_repro else
                      'BUILD' if (res['A_over_D'] >= 0.5 and res['A_share_of_pairs'] >= 0.01) else
                      'STOP' if res['A_over_D'] < 0.25 else 'BETWEEN: no build before 31 Dec')
    res['seconds'] = round(time.time() - t0)
    OUT.write_text(json.dumps(res, indent=1))
    np.save(OUT.with_suffix('.rows.npy'), R)
    print(json.dumps(res, indent=1), flush=True)


def maj(x):
    if len(x) == 0:
        return -1
    vals, cnt = np.unique(x, return_counts=True)
    i = np.argmax(cnt)
    return int(vals[i]) if cnt[i] * 2 > len(x) else -1


if __name__ == '__main__':
    main()
