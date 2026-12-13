# waits for the full WSM inference (infer_wsm.done), then builds the store on the CPU: gate, and write only if the
# registered sanity gate passes. Polls files only. Log: post_infer.log
import json, os, subprocess, time
W = 'C:/WindInf/wsm/'
LOG = open(W + 'post_infer.log', 'a', buffering=1)
def log(s): LOG.write(f'{time.strftime("%m-%d %H:%M:%S")} {s}\n')
while not os.path.exists(W + 'infer_wsm.done'):
    time.sleep(60)
d = open(W + 'infer_wsm.done').read().strip()
log(f'infer_wsm.done: {d}')
if not d.startswith('ok'):
    log('inference did not finish ok; no store built'); raise SystemExit(1)
PY = 'C:/WindInf/b1/venv/Scripts/python.exe'
r = subprocess.run([PY, '-I', W + 'build_store.py', 'gate'], capture_output=True, text=True, cwd=W)
log(f'gate rc={r.returncode}\n{r.stdout[-3000:]}{r.stderr[-2000:]}')
g = json.load(open(W + 'gate_wsm.json'))
if not g.get('gate_pass'):
    log('G-wsm FAILS (registered): no WSM store; B2 stops at the WSM arm'); open(W + 'post_infer.done', 'w').write('gate_fail'); raise SystemExit(0)
r = subprocess.run([PY, '-I', W + 'build_store.py', 'write'], capture_output=True, text=True, cwd=W)
log(f'write rc={r.returncode}\n{r.stdout[-2000:]}{r.stderr[-2000:]}')
open(W + 'post_infer.done', 'w').write('ok' if r.returncode == 0 else 'write_failed')
import shutil
shutil.rmtree(W + 'ct', ignore_errors=True)   # the band CT is public and re-downloadable; frees C: for the fits
log('ct cache removed')
