"""B2 prep: which WSM cubes and which CT chunks the band rays need (CPU only).
Rays: windcon store_core230 (B1's file). Band rays: mid z of their crossing span in [1500, 4800) (NOTES, B2).
Samples t = 0..383 (the slab length; anchor_sample 192), inside the volume. Cube grid: inner boxes of 144 voxels
at multiples of 144; a cube is its inner box +-24 (192^3). Writes plan.npz: band ray ids, cube ids (kz,ky,kx), chunk keys.
"""
import numpy as np, json
S = 'C:/WindInf/b1/data/rays/PHerc0332_whole_scroll_ray_store/store_core230/shard_00000/'
SHAPE = np.array([8398, 3941, 3941])
INNER, MARGIN, SIDE, CH = 144, 24, 192, 128
ZB = (1500, 4800)
NT = 384

o = np.load(S + 'ray_origin_zyx.npy').astype(np.float64)
st = np.load(S + 'ray_step_zyx.npy').astype(np.float64)
off = np.load(S + 'crossing_offsets.npy'); t = np.load(S + 'crossing_t.npy')
t0 = t[off[:-1]]; t1 = t[off[1:] - 1]
zmid = o[:, 0] + st[:, 0] * (t0 + t1) / 2
band = np.where((zmid >= ZB[0]) & (zmid < ZB[1]))[0]
print('band rays', len(band), 'of', len(o))

cubes = set()
ts = np.arange(NT, dtype=np.float64)
for i0 in range(0, len(band), 5000):
    ids = band[i0:i0 + 5000]
    p = o[ids, None, :] + ts[None, :, None] * st[ids, None, :]          # (n, NT, 3)
    p = p.reshape(-1, 3)
    ok = np.all((p >= 0) & (p <= SHAPE - 1), axis=1)
    k = np.floor(p[ok] / INNER).astype(np.int64)
    cubes.update(map(tuple, np.unique(k, axis=0)))
cubes = np.array(sorted(cubes), dtype=np.int64)
print('cubes', len(cubes))

chunks = set()
for kz, ky, kx in cubes:
    lo = np.array([kz, ky, kx]) * INNER - MARGIN
    hi = lo + SIDE
    lo = np.maximum(lo, 0); hi = np.minimum(hi, SHAPE)
    c0 = lo // CH; c1 = (hi - 1) // CH
    for a in range(c0[0], c1[0] + 1):
        for b in range(c0[1], c1[1] + 1):
            for c in range(c0[2], c1[2] + 1):
                chunks.add((a, b, c))
chunks = np.array(sorted(chunks), dtype=np.int64)
print('chunk keys', len(chunks), 'z rows', chunks[:, 0].min(), chunks[:, 0].max())
np.savez('C:/WindInf/wsm/plan.npz', band=band, cubes=cubes, chunks=chunks)
