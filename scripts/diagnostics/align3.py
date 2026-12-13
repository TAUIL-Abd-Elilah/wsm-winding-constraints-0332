exec(open('align.py').read().split("K=np.arange")[0])
from collections import Counter
st=Counter(); sp_=[]; cw=[]; ww=0; n=0; rnd=np.random.default_rng(0); prof=[]; K=np.arange(-8,9); prw=[]
for c in np.unique(cube):
    m=cube==c; o=np.argsort(pid[m]); p=pid[m][o]; bb=b[m][o]; pp=ph[m][o]; j=p//384; t=p%384; lo=np.array([c//1000000,c//1000%1000,c%1000])*144-24
    cv=map_coordinates(cube_ct(lo).astype(np.float32),(O[band[j]]+t[:,None]*S[band[j]]-lo).T,order=1); z=[]
    for r in np.unique(j):
        s=j==r; tt=t[s]; x=bb[s]; y=pp[s]; v=cv[s]
        if len(tt)<40: continue
        cand=[i for i in range(1,len(x)-1) if x[i]>=.5 and x[i]>=x[i-1] and x[i]>x[i+1]]
        keep=[]
        for i in sorted(cand,key=lambda i:-x[i]):
            if all(abs(i-k)>=4 for k in keep): keep.append(i)
        keep=np.sort(keep).astype(int)
        w=ct[off[band[r]]:off[band[r]+1]]; w=w[(w>=tt[0])&(w<=tt[-1])]; ww+=len(w); n+=len(keep)
        for i in keep:
            z.append(y[i]); 
            if 8<=i<len(v)-8: prof.append(v[i-8:i+9])
        for q in w:
            q=int(round(q-tt[0]))
            if 8<=q<len(v)-8: prw.append(v[q-8:q+9])
        if len(keep)>1: st.update(np.abs(np.rint(np.diff(y[keep]))).astype(int).tolist()); sp_+=np.diff(tt[keep]).tolist()
    e=np.exp(2j*np.pi*np.array(z)).mean(); print(c,'phase lock at band peaks %.2f'%abs(e))
tot=sum(st.values()); print('peaks',n,'windcon',ww,'raw share %.2f'%(n/ww)); print('steps',{k:round(v/tot,3) for k,v in sorted(st.items())},'median spacing',np.median(sp_))
print('CT around WSM peaks    ',np.round(np.mean(prof,0),1).tolist()); print('CT around windcon cross',np.round(np.mean(prw,0),1).tolist())
