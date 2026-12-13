import importlib.util,sys,json,numpy as np
from pathlib import Path
from scipy.ndimage import map_coordinates
import numcodecs
sp=importlib.util.spec_from_file_location('bs','C:/WindInf/wsm/build_store.py'); bs=importlib.util.module_from_spec(sp); sp.loader.exec_module(bs)
rays,_=bs.wc.load_store(Path(bs.CORE)); band=np.load('plan.npz')['band']
O=rays['ray_origin_zyx'].astype(float); S=rays['ray_step_zyx'].astype(float)
off=np.r_[0,np.cumsum(rays['crossing_counts'])]; ct=rays['crossing_t'].astype(float)
codec=numcodecs.Zstd(level=1)
def cube_ct(lo,side=192):
    v=np.zeros((side,)*3,np.uint8); lo=np.array(lo)
    import itertools,os
    for c in itertools.product(*[range(max(l,0)//128,(l+side-1)//128+1) for l in lo]):
        f='ct/%d.%d.%d.zst'%c
        if not os.path.exists(f): continue
        b=np.frombuffer(codec.decode(open(f,'rb').read()),np.uint8).reshape(128,128,128); cl=np.array(c)*128
        a=np.maximum(lo,cl); e=np.minimum(lo+side,cl+128)
        v[tuple(slice(a[i]-lo[i],e[i]-lo[i]) for i in range(3))]=b[tuple(slice(a[i]-cl[i],e[i]-cl[i]) for i in range(3))]
    return v
d=np.load('samples/test_slab_22.npz'); pid,cube,b,ph=d['pid'],d['cube'],d['band'].astype(float),d['phase'].astype(float)
K=np.arange(-12,13); CT_=[];B_=[];F_=[];corr=[]; fr=[];fb=[];fc=[]
for c in np.unique(cube):
    kz,ky,kx=c//1000000,c//1000%1000,c%1000; lo=np.array([kz,ky,kx])*144-24; vol=cube_ct(lo).astype(np.float32)
    m=cube==c; o=np.argsort(pid[m]); p=pid[m][o]; bb=b[m][o]; pp=ph[m][o]; j=p//384; t=p%384
    pos=O[band[j]]+t[:,None]*S[band[j]]-lo; cv=map_coordinates(vol,pos.T,order=1)
    fr.append(pp%1); fb.append(bb); fc.append(cv)
    for r in np.unique(j):
        s=j==r; tt=t[s]
        if len(tt)<40: continue
        w=ct[off[band[r]]:off[band[r]+1]]; w=w[(w>tt[0]+12)&(w<tt[-1]-12)]
        if not len(w): continue
        CT_.append(np.array([np.interp(w+k,tt,cv[s]) for k in K]).T); B_.append(np.array([np.interp(w+k,tt,bb[s]) for k in K]).T)
        F_.append(np.interp(w,tt,pp[s])%1); corr.append(np.corrcoef(cv[s],bb[s])[0,1])
CT_=np.concatenate(CT_);B_=np.concatenate(B_);F_=np.concatenate(F_);fr=np.concatenate(fr);fb=np.concatenate(fb);fc=np.concatenate(fc)
print('offset',K.tolist()); print('CT  ',np.round(CT_.mean(0),1).tolist()); print('band',np.round(B_.mean(0),3).tolist())
print('corr(CT,band) along rays, median',np.nanmedian(corr))
z=np.exp(2j*np.pi*F_).mean(); print('frac(phase) at windcon crossings: concentration %.3f at %.2f'%(abs(z),(np.angle(z)/2/np.pi)%1))
q=(fr*10).astype(int)
print('band by frac phase',[round(fb[q==i].mean(),3) for i in range(10)]); print('CT by frac phase',[round(float(fc[q==i].mean()),1) for i in range(10)])
