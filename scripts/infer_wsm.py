"""B2 inference (GPU job, via the gpuq queue): the team's winding surface model (WSM) over the cubes that the band rays
of windcon's 0332 store pass through; records band_p and phase at every ray sample inside each cube's extended box.

  infer_wsm.py [--test N]      --test: only the N fullest cubes of the middle slab (timing + sanity), no deletion

Cubes: inner boxes of 144 voxels on a grid at multiples of 144; a cube = inner box +- 24 (192^3), level 2 of the
0332 masked scan (9.596 um), chunks from C:/WindInf/wsm/ct (dl_ct.py); stored chunks not yet on disk are waited for,
chunks the scan does not store are zeros. A sample (ray r, t = 0..383) is recorded in every cube whose extended box
[4, 188) holds it; build_store.py uses the home cube (inner box) for band_p and the cube of a crossing pair's
midpoint for both phases (NOTES, B2). Per slab kz: samples/slab_<kz>.npz (pid = r*384 + t into plan band order,
cube = kz*1e6 + ky*1e3 + kx, band f16, phase f32). After a slab, CT rows no later cube needs are deleted.
GPU: per-process memory fraction 0.8 (no shared VRAM), bf16 autocast as the team's patch_grow.py, EMA weights.
"""
import json, math, os, sys, time, types, argparse
import numpy as np

V = 'D:/Kollesis/ext/villa_main'
sys.path.insert(0, f'{V}/dinovol')
for name, path in [('vesuvius', f'{V}/vesuvius/src/vesuvius'),
                   ('vesuvius.neural_tracing', f'{V}/vesuvius/src/vesuvius/neural_tracing'),
                   ('vesuvius.neural_tracing.winding_models', f'{V}/vesuvius/src/vesuvius/neural_tracing/winding_models')]:
    m = types.ModuleType(name); m.__path__ = [path]; sys.modules[name] = m   # skip the package __init__ side effects
import torch
import torch.nn.functional as F
from numcodecs import Zstd
from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasSurfaceModel

W = 'C:/WindInf/wsm/'
CKPT = W + 'atlas_joint_192_v4_step9000.pt'
CKPT_SIZE = 1945523111
STORE = 'C:/WindInf/b1/data/rays/PHerc0332_whole_scroll_ray_store/store_core230/shard_00000/'
SHAPE = np.array([8398, 3941, 3941])
INNER, MARGIN, SIDE, CH, EXT, NT = 144, 24, 192, 128, 4, 384
CT = W + 'ct/'
OUT = W + 'samples/'
LOG = open(W + 'infer_wsm.log', 'a', buffering=1)
codec = Zstd(level=1)


def log(s):
    LOG.write(f'{time.strftime("%m-%d %H:%M:%S")} {s}\n')


def load_model(dev):
    """load_surface_model of villa's atlas_surface/patch_grow.py (f182f60bd), copied without its vc_reader import."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('high')
    ckpt = torch.load(CKPT, map_location='cpu', weights_only=False)
    raw = {k.replace('_orig_mod.', ''): v for k, v in ckpt['model'].items()}
    meta = {}
    for key in ('args', 'cfg'):
        if isinstance(ckpt.get(key), dict):
            meta.update(ckpt[key])
    n_uv = int(raw['uv_query'].shape[1])
    coarse = int(meta.get('coarse_grid', round(math.sqrt(n_uv))))
    fine = int(meta.get('fine_grid', (coarse - 1) * 2 + 1))
    dim = int(meta.get('surface_dim', meta.get('dim', raw['uv_query'].shape[-1])))
    heads = int(meta.get('surface_heads', meta.get('heads', 8 if dim == 256 else max(1, dim // 32))))
    blocks = {int(k.split('.')[1]) for k in raw if k.startswith('blocks.')}
    res = {int(k.split('.')[2]) for k in raw if k.startswith('refiners.0.') and '.net.' in k}
    dils = meta.get('refine_dilations')
    tok = meta.get('token_refine_dilations')
    kw = dict(winding_ckpt=None, dim=dim, heads=heads, num_layers=int(meta.get('surface_layers', meta.get('num_layers', len(blocks) or 4))),
              coarse_grid=coarse, fine_grid=fine, spacing=float(meta.get('spacing', 4.0)),
              refine_channels=int(meta.get('refine_channels', raw['refine_delta.0.weight'].shape[1])),
              refine_dilations=tuple(int(d) for d in dils) if dils is not None else (1,) * (len(res) or 3),
              use_local_normal_input=bool(meta.get('use_local_normal_input', False)),
              use_local_refine_frame=bool(meta.get('use_local_refine_frame', False)),
              detach_physical_heads_for_surface=bool(meta.get('detach_physical_heads_for_surface', False)),
              use_pooled_kv_deformable=bool(meta.get('use_pooled_kv_deformable', False)),
              use_cross_sheet_attn=bool(meta.get('use_cross_sheet_attn', False)),
              cross_sheet_pool_grid=int(meta.get('cross_sheet_pool_grid', 5)),
              coarse_span_scale=float(meta.get('coarse_span_scale', 1.0)),
              embed_dim=int(meta.get('embed_dim', 32)),
              half_res_winding_heads=bool(meta.get('half_res_winding_heads', False)),
              token_refine_dilations=tuple(int(d) for d in tok) if tok else (),
              freeze_encoder=True, pretrained_atlas=False)
    if meta.get('refine_radii') is not None:
        kw['refine_radii'] = tuple(tuple(float(v) for v in r) for r in meta['refine_radii'])
    if meta.get('refine_caps') is not None:
        kw['refine_caps'] = tuple(float(v) for v in meta['refine_caps'])
    model = AtlasSurfaceModel(**kw)
    model.load_state_dict(raw, strict=True)
    n_ema = 0
    if isinstance(ckpt.get('ema'), dict):
        pm = dict(model.named_parameters())
        for k, v in ckpt['ema'].items():
            kc = k.replace('_orig_mod.', '')
            if kc in pm and pm[kc].shape == v.shape:
                pm[kc].data.copy_(v); n_ema += 1
    log(f'model: side {meta.get("side")} half_res_winding_heads {kw["half_res_winding_heads"]} ema params {n_ema}; '
        f'step {ckpt.get("step")}')
    del ckpt
    return model.to(dev).eval()


def read_cube(kz, ky, kx, present, wait=True):
    lo = np.array([kz, ky, kx]) * INNER - MARGIN
    ct = np.zeros((SIDE, SIDE, SIDE), np.uint8)
    glo = np.maximum(lo, 0); ghi = np.minimum(lo + SIDE, SHAPE)
    c0 = glo // CH; c1 = (ghi - 1) // CH
    for a in range(c0[0], c1[0] + 1):
        for b in range(c0[1], c1[1] + 1):
            for c in range(c0[2], c1[2] + 1):
                if (a, b, c) not in present:
                    continue
                f = f'{CT}{a}.{b}.{c}.zst'
                t0 = time.time()
                while not os.path.exists(f):
                    if not wait:
                        raise FileNotFoundError(f)
                    if time.time() - t0 > 6 * 3600:
                        raise TimeoutError(f'chunk {f} not fetched after 6 h')
                    time.sleep(10)
                blk = np.frombuffer(codec.decode(open(f, 'rb').read()), np.uint8).reshape(CH, CH, CH)
                clo = np.array([a, b, c]) * CH
                s0 = np.maximum(glo, clo); s1 = np.minimum(ghi, clo + CH)
                ct[tuple(slice(s0[i] - lo[i], s1[i] - lo[i]) for i in range(3))] = \
                    blk[tuple(slice(s0[i] - clo[i], s1[i] - clo[i]) for i in range(3))]
    return ct


def slab_points(kz, o, st):
    """Samples (pid, zyx) of the band rays inside the extended z range of slab kz."""
    zlo = kz * INNER - MARGIN + EXT; zhi = kz * INNER - MARGIN + SIDE - EXT
    sz = st[:, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        ta = np.where(sz != 0, (zlo - o[:, 0]) / sz, np.where((o[:, 0] >= zlo) & (o[:, 0] < zhi), -np.inf, np.inf))
        tb = np.where(sz != 0, (zhi - o[:, 0]) / sz, np.where((o[:, 0] >= zlo) & (o[:, 0] < zhi), np.inf, -np.inf))
    t0 = np.clip(np.ceil(np.minimum(ta, tb)), 0, NT); t1 = np.clip(np.floor(np.maximum(ta, tb)), -1, NT - 1)
    rays = np.flatnonzero(t1 >= t0)
    if not len(rays):
        return np.zeros(0, np.int64), np.zeros((0, 3))
    n = (t1[rays] - t0[rays] + 1).astype(np.int64)
    r = np.repeat(rays, n)
    t = np.repeat(t0[rays], n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    p = o[r] + t[:, None] * st[r]
    ok = np.all((p >= 0) & (p <= SHAPE - 1), axis=1) & (p[:, 0] >= zlo) & (p[:, 0] < zhi)
    return (r * NT + t.astype(np.int64))[ok], p[ok]


def cube_candidates(v):
    """Cube indices along one axis whose extended box holds coordinate v (1 or 2 of them)."""
    hi = np.floor((v + MARGIN - EXT) / INNER).astype(np.int64)
    lo = np.floor((v - (SIDE - MARGIN - EXT)) / INNER).astype(np.int64) + 1
    return lo, hi


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--test', type=int, default=0); ap.add_argument('--slab', type=int, default=None); a = ap.parse_args()
    assert os.path.getsize(CKPT) == CKPT_SIZE, 'checkpoint incomplete'
    os.makedirs(OUT, exist_ok=True)
    dev = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(0.8)
    plan = np.load(W + 'plan.npz')
    band = plan['band']; cubes = plan['cubes']
    present = set(tuple(c) for c in json.load(open(W + 'chunks_present.json')))
    o_all = np.load(STORE + 'ray_origin_zyx.npy').astype(np.float64)
    s_all = np.load(STORE + 'ray_step_zyx.npy').astype(np.float64)
    o, st = o_all[band], s_all[band]
    model = load_model(dev)
    planned = {}
    for kz, ky, kx in cubes:
        planned.setdefault(int(kz), set()).add((int(ky), int(kx)))
    slabs = sorted(planned)
    if a.test:   # the lowest slab with cubes whose stored chunks are all on disk now; never waits for a download
        def local(kz, ky, kx):
            try:
                read_cube(kz, ky, kx, present, wait=False); return True
            except FileNotFoundError:
                return False
        slabs = [a.slab] if a.slab is not None else [next(kz for kz in slabs if any(local(kz, ky, kx) for ky, kx in planned[kz]))]
    log(f'start: {len(band)} band rays, {len(cubes)} cubes, slabs {slabs[0]}-{slabs[-1]}, test {a.test}')
    for kz in slabs:
        fn = f'{OUT}slab_{kz}.npz'
        if os.path.exists(fn) and not a.test:
            continue
        t_slab = time.time()
        pid, p = slab_points(kz, o, st)
        ylo, yhi = cube_candidates(p[:, 1]); xlo, xhi = cube_candidates(p[:, 2])
        recs = {}
        for dy in (0, 1):
            for dx in (0, 1):
                ky = ylo + dy; kx = xlo + dx
                m = (ky <= yhi) & (kx <= xhi)
                key = ky[m] * 100000 + kx[m]
                idx = np.flatnonzero(m)
                order = np.argsort(key, kind='stable')
                ks, starts = np.unique(key[order], return_index=True)
                ends = np.r_[starts[1:], len(order)]
                for k, s0, s1 in zip(ks, starts, ends):
                    recs.setdefault(int(k), []).append(idx[order[s0:s1]])
        todo = [(k // 100000, k % 100000) for k in recs if (k // 100000, k % 100000) in planned[kz]]
        if a.test:
            todo = [c for c in todo if local(kz, c[0], c[1])]
            todo = sorted(todo, key=lambda c: -sum(len(x) for x in recs[c[0] * 100000 + c[1]]))[:a.test]
        out_pid, out_cube, out_band, out_phase = [], [], [], []
        n_zero = n_run = 0; t_gpu = 0.0
        for ky, kx in sorted(todo):
            sel = np.concatenate(recs[ky * 100000 + kx])
            ct = read_cube(kz, ky, kx, present, wait=not a.test)
            if not ct.any():
                n_zero += 1
                band_v = np.zeros(len(sel), np.float16); ph_v = np.full(len(sel), np.nan, np.float32)
            else:
                n_run += 1
                tg = time.time()
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    x = torch.from_numpy(ct).to(dev)[None]
                    w = model.winding.forward_with_features(x, allow_grad=False)
                bp = w['band'].float().sigmoid()
                ph = w['phase'].float()
                if ph.shape[-1] != SIDE:
                    ph = F.interpolate(ph, size=(SIDE, SIDE, SIDE), mode='trilinear', align_corners=False)
                vol = torch.cat([bp, ph], 1)                                     # (1, 2, D, H, W)
                loc = p[sel] - (np.array([kz, ky, kx]) * INNER - MARGIN)
                g = torch.from_numpy((loc[:, ::-1] / (SIDE - 1) * 2 - 1).astype(np.float32)).to(dev)
                smp = F.grid_sample(vol, g.view(1, -1, 1, 1, 3), mode='bilinear', align_corners=True)[0, :, :, 0, 0]
                band_v = smp[0].cpu().numpy().astype(np.float16); ph_v = smp[1].cpu().numpy().astype(np.float32)
                torch.cuda.synchronize(); t_gpu += time.time() - tg
                if a.test:
                    log(f'test cube {kz},{ky},{kx}: {len(sel)} samples, band>0.5 {float((band_v > 0.5).mean()):.3f}, '
                        f'phase range {np.nanmin(ph_v):.2f}..{np.nanmax(ph_v):.2f}, band shape {tuple(w["band"].shape)}, '
                        f'phase shape {tuple(w["phase"].shape)}, {time.time() - tg:.2f} s, '
                        f'max mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB')
                del w, bp, ph, vol
            out_pid.append(pid[sel]); out_cube.append(np.full(len(sel), kz * 1000000 + ky * 1000 + kx, np.int32))
            out_band.append(band_v); out_phase.append(ph_v)
        res = dict(pid=np.concatenate(out_pid), cube=np.concatenate(out_cube), band=np.concatenate(out_band),
                   phase=np.concatenate(out_phase))
        np.savez(fn + '.part.npz' if not a.test else f'{OUT}test_slab_{kz}.npz', **res)
        if not a.test:
            os.replace(fn + '.part.npz', fn)
        log(f'slab {kz}: {len(todo)} cubes ({n_run} run, {n_zero} empty), {len(res["pid"]):,} records, '
            f'gpu {t_gpu:.0f} s, wall {time.time() - t_slab:.0f} s')
        if not a.test:   # CT rows no later slab reads
            nxt = (kz + 1) * INNER - MARGIN
            for f in os.listdir(CT):
                if f.endswith('.zst') and (int(f.split('.')[0]) + 1) * CH <= nxt:
                    zc = int(f.split('.')[0]); os.remove(CT + f); open(f'{CT}row_{zc}.gone', 'w').close()
    log('done' if not a.test else 'test done')
    if not a.test:
        open(W + 'infer_wsm.done', 'w').write('ok')


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        import traceback
        log('FAILED ' + traceback.format_exc().replace('\n', ' | '))
        raise
