# Does the bg cluster help D5 ring matching? best-site score in same-cluster vs other-cluster vs random clean.
import pickle, numpy as np, pandas as pd
from common import *
from s3 import cell_block, ring_idx
d=pickle.load(open(OUT+'/s1.pkl','rb')); cd,F,keys,clus,clean=d['cd'],d['F'],d['keys'],d['clus'],d['clean']
rng=np.random.default_rng(0)
X=np.sqrt(np.array([hist(keys[i],F[i][1]<.5) for i in clean])); dk=np.array([F[i][1].mean() for i in clean])
def best(r,nid):
    r0,r1,c0,c1=cell_block(r.x,r.y,r.w,r.h); ri=ring_idx(r0,r1,c0,c1,False)
    sk=keys[r.img][ri][F[r.img][1][ri]<.5]; hs=np.bincount(sk,minlength=243)/max(1,len(sk))
    bh,bw=r1-r0,c1-c0; s=0
    for i in range(0,4-bh):
        for j in range(0,25-bw):
            ti=ring_idx(i,i+bh,j,j+bw,True); ok=F[nid][1][ti]<.5
            ht=np.bincount(keys[nid][ti][ok],minlength=243)/max(1,ok.sum()); s=max(s,np.minimum(hs,ht).sum())
    return s
rows=[]
for c in (1,2,3,4):
    lab=((X[:,None]-clus[c]['cent'][None])**2).sum(-1).argmin(1)
    for r in cd[cd.cls==c].sample(80,random_state=1).itertuples():
        for arm,pool in [('same',np.where((lab==r.clu)&(dk<.05))[0]),('other',np.where((lab!=r.clu)&(dk<.05))[0]),('random',np.where(dk<.05)[0])]:
            for i in rng.choice(pool,8,replace=False): rows.append((c,arm,best(r,clean[i])))
o=pd.DataFrame(rows,columns=['c','arm','s'])
print(o.pivot_table(index='c',columns='arm',values='s',aggfunc='mean').round(3))
print('all',o.groupby('arm').s.mean().round(3).to_dict())
