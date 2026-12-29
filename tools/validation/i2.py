import pickle, numpy as np, pandas as pd
from skimage.measure import regionprops
from common import *
d=pickle.load(open(OUT+'/s1.pkl','rb')); cd=d['cd']
rows=[]
for r in cd.itertuples():
    m=np.unpackbits(r.m)[:r.mshape[0]*r.mshape[1]].reshape(r.mshape).astype(np.uint8)
    p=regionprops(m)[0]; ev=np.sort(np.linalg.eigvalsh(np.cov(np.argwhere(m).T)))[::-1]
    lin=(ev[0]-ev[1])/ev[0] if ev[0]>1e-6 else 0
    asp=p.major_axis_length/max(p.minor_axis_length,1e-6)
    rows.append((r.cls,lin,asp,p.solidity))
x=pd.DataFrame(rows,columns=['c','lin','asp','sol'])
def casda(r,hl=.85,ha=5.,la=2.,hs=.9,irs=.75):
    if r.lin>hl and r.asp>ha: return 'linear_scratch'
    if r.sol<irs: return 'irregular'
    if r.asp<la and r.sol>hs: return 'compact_blob'
    return 'general'
x['casda']=[casda(r) for r in x.itertuples()]
x['casda070']=[casda(r,hl=.70) for r in x.itertuples()]
for col in ('casda','casda070'):
    print(col); print(pd.crosstab(x.c,x[col]))
print(x.groupby('c')[['lin','asp','sol']].median().round(2))
x.to_pickle(OUT+'/i2.pkl')
