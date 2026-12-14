"""B2 copy of B1's analysis (registered 8 Dec 06:21, before any ray stage-b number; promote.py stays the only B1 decision).

Slice-line winding jumps, as the frozen scorer counts them (slice_eval_frozen.score_frozen): along each of the 51
slice lines, a jump is a pair of consecutive scored points whose model winding coordinate differs by > 0.5, i.e. the
fitted spiral switches sheets along one true sheet line. Per seed, paired over lines between Hx_<stage>_RAY_s<seed>
and Hx_<stage>_NTW_s<seed>: total jump difference, lines up / down / same, bootstrap CI90 of the total (20,000
resamples of lines, random seed 0).

Registered call (stage b, both seeds): "rays cut jumps" only if BOTH seeds have CI90 upper < 0 AND more lines down
than up; otherwise "not shown". Reported beside promote's verdict as a secondary result, never instead of it.

    python -I jumps_paired.py [a|b]      (default b; prints every seed whose two held passes are scored)
"""
import glob
import json
import os
import random
import sys

O = 'C:/WindInf/b2/run/D/out'
TAGS = {'a': 'Va_{p}_s{s}_10k', 'b': 'Vb_{p}_s{s}_25k'}


def scores(tag):
    c = sorted(p for p in glob.glob(f'{O}/*-patch_Hx_{tag}')
               if os.path.basename(p).split('-patch_', 1)[-1] == 'Hx_' + tag)
    f = c and f'{c[-1]}/scores_trim.json'
    if not f or not os.path.exists(f):
        return None
    w = json.load(open(f))['slice']['windows']['all']
    return {r['seq']: r['jumps'] for r in w['per_line']}, w['jumps_per_1k']


def paired(a, b, B=20000, seed=0):
    seqs = sorted(set(a) & set(b))
    d = [a[s] - b[s] for s in seqs]
    rng = random.Random(seed)
    n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) for _ in range(B))
    return dict(lines=n, total=sum(d), up=sum(x > 0 for x in d), down=sum(x < 0 for x in d),
                same=sum(x == 0 for x in d), lo=bs[int(0.05 * B)], hi=bs[int(0.95 * B)],
                churn=sum(abs(x) for x in d), ja=sum(a[s] for s in seqs), jb=sum(b[s] for s in seqs))


def main():
    st = sys.argv[1] if len(sys.argv) > 1 else 'b'
    calls = []
    for s in (1, 2):
        r, n = scores(TAGS[st].format(p='AFW', s=s)), scores(TAGS[st].format(p='AFR', s=s))
        if not r or not n:
            print(f'seed {s} stage {st}: not scored yet')
            continue
        p = paired(r[0], n[0])
        ok = p['hi'] < 0 and p['down'] > p['up']
        calls.append(ok)
        print(f"seed {s} stage {st}: jumps WSM {p['ja']} vs RAY {p['jb']} (per 1k {r[1]:.3f} vs {n[1]:.3f}); "
              f"total diff {p['total']:+d}, lines down {p['down']} / up {p['up']} / same {p['same']}, "
              f"CI90 [{p['lo']:+d}, {p['hi']:+d}], churn {p['churn']} -> {'meets' if ok else 'does not meet'} the bar")
    if st == 'b' and len(calls) == 2:
        print('JUMP CALL (B1 bar applied for reporting; B2 registered jumps as reported, no bar):', 'WSM cuts jumps (report only, not registered for B2)' if all(calls) else 'not shown')


if __name__ == '__main__':
    main()
