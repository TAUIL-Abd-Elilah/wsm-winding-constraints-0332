"""B2 CT prefetch (CPU, network): the stored chunks the band cubes need, in z order, into C:/WindInf/wsm/ct/
as zstd (numcodecs) files z.y.x.zst. Keeps at most CAP_GB on disk: waits while the cache is fuller (the inference
job deletes chunk rows it has finished). Restartable: existing files and rows marked done (ct/row_<z>.gone) are skipped.
Writes dl_ct.log; dl_ct.done when every chunk was fetched once.
"""
import json, os, time, threading, urllib.request, queue, sys
import numpy as np
from numcodecs import Zstd

B = ('https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332/volumes/'
     '20251211183505-2.399um-0.2m-78keV-masked.zarr/2/')
D = 'C:/WindInf/wsm/ct/'
CAP_GB = float(os.environ.get('B2_CT_CAP_GB', '10'))
THREADS = int(os.environ.get('B2_CT_THREADS', '8'))
os.makedirs(D, exist_ok=True)
have = [tuple(c) for c in json.load(open('C:/WindInf/wsm/chunks_present.json'))]
have.sort()
log = open('C:/WindInf/wsm/dl_ct.log', 'a', buffering=1)
codec = Zstd(level=1)


def cache_gb():
    return sum(e.stat().st_size for e in os.scandir(D) if e.name.endswith('.zst')) / 1e9


def fetch(c):
    f = f'{D}{c[0]}.{c[1]}.{c[2]}.zst'
    if os.path.exists(f) or os.path.exists(f'{D}row_{c[0]}.gone'):
        return 0
    for a in range(30):
        try:
            b = urllib.request.urlopen(B + f'{c[0]}/{c[1]}/{c[2]}', timeout=180).read()
            if len(b) != 128 ** 3:
                raise IOError(f'size {len(b)}')
            e = codec.encode(np.frombuffer(b, np.uint8))
            with open(f + '.part', 'wb') as fh:
                fh.write(e)
            os.replace(f + '.part', f)
            return len(b)
        except Exception as ex:
            log.write(f'{time.strftime("%m-%d %H:%M:%S")} retry {c} {a}: {ex}\n')
            time.sleep(min(60, 5 * (a + 1)))
    log.write(f'{time.strftime("%m-%d %H:%M:%S")} FAILED {c}\n')
    return -1


q = queue.Queue()
for c in have:
    q.put(c)
lock = threading.Lock()
stat = {'bytes': 0, 'n': 0, 'fail': 0}
t0 = time.time()


def worker():
    while True:
        try:
            c = q.get_nowait()
        except queue.Empty:
            return
        while cache_gb() > CAP_GB:
            time.sleep(30)
        r = fetch(c)
        with lock:
            if r < 0:
                stat['fail'] += 1
            else:
                stat['bytes'] += r
                stat['n'] += 1
            if stat['n'] % 100 == 0:
                el = time.time() - t0
                log.write(f'{time.strftime("%m-%d %H:%M:%S")} {stat["n"]}/{len(have)} chunks, '
                          f'{stat["bytes"] / el / 1e6:.2f} MB/s, last row {c[0]}, cache {cache_gb():.1f} GB, '
                          f'fail {stat["fail"]}\n')


ts = [threading.Thread(target=worker, daemon=True) for _ in range(THREADS)]
for t in ts:
    t.start()
for t in ts:
    t.join()
log.write(f'{time.strftime("%m-%d %H:%M:%S")} END {stat}\n')
open('C:/WindInf/wsm/dl_ct.done', 'w').write(json.dumps(stat))
