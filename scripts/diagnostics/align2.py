# CT brightness around windcon crossings over many rays fully inside the local CT cache; several t conventions and z strata
import numpy as np, importlib.util, os, collections
from pathlib import Path
import numcodecs
sp=importlib.util.spec_from_file_location('bs','C:/WindInf/wsm/build_store.py'); bs=importlib.util.module_from_spec(sp); sp.loader.exec_module(bs)
rays,_=bs.wc.load_store(Path(bs.CORE)); band=np.load('plan.npz')['band']
O=rays['ray_origin_zyx'].astype(float); S=rays['ray_step_zyx'].astype(float); off=np.r_[0,np.cumsum(rays['crossing_counts'])]; ct=rays['crossing_t'].astype(float)
codec=numcodecs.Zstd(level=1); have=set(f[:-4] for f in os.listdir('ct') if f.endswith('.zst')); cache=collections.OrderedDict()
def chunk(k):
    if k not in cache:
        cache[k]=np.frombuffer(codec.decode(open('ct/%d.%d.%d.zst'%k,'rb').read()),np.uint8).reshape(128,128,128)
        if len(cache)>600: cache.popitem(last=False)
    return cache[k]
def sample(p):
    q=np.rint(p).astype(int); v=np.full(len(q),np.nan)
    for k in set(map(tuple,q//128)):
        if '%d.%d.%d'%k in have:
            m=(q//128==k).all(1); c=q[m]%128; v[m]=chunk(k)[c[:,0],c[:,1],c[:,2]]
    return v
rng=np.random.default_rng(1); pick=np.sort(rng.choice(band,3000,replace=False)); pick=pick[np.argsort(O[pick,0])]
t=np.arange(384.); P=[]
for r in pick: P.append(sample(O[r]+t[:,None]*S[r]))
P=np.array(P); ok=np.isfinite(P).all(1); P=P[ok]; pick=pick[ok]; print('rays',len(pick))
K=np.arange(-10,11)
def prof(f,sel=None):
    a=[]
    for i,r in enumerate(pick):
        if sel is not None and not sel[i]: continue
        w=f(ct[off[r]:off[r+1]]); w=w[(w>12)&(w<371)]
        if len(w): a.append(np.array([np.interp(w+k,t,P[i]) for k in K]).T)
    a=np.concatenate(a); return np.round(a.mean(0),1).tolist(), len(a)
for n,f in {'t':lambda w:w,'t+192':lambda w:w+192,'t-192':lambda w:w-192,'383-t':lambda w:383-w,'2t':lambda w:2*w,'t/2':lambda w:w/2}.items():
    try: print(n,prof(f))
    except Exception as e: print(n,e)
z=O[pick,0]
for a,b in ((1300,2200),(2200,3100),(3100,4000),(4000,5000)):
    s=(z>=a)&(z<b)
    if s.sum()>20: print('z',a,b,prof(lambda w:w,s))
