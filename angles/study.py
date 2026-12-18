"""Calibration first. Store decisions per independent simulated configuration."""
import json,hashlib,csv,os,sys
from pathlib import Path
import numpy as np
import plant,observe as o
seeds={'R2':(63122,17936,35401,3),'R3':(63123,17937,35402,4)}
jitters=[10,50,100]
keys=['six','all','split','pair']
def scores(y):
    out=o.phase_scores(y,14)
    x=o.contrast(y)
    i,j=np.triu_indices(80,1)
    parts=[]
    for a in range(0,len(x),96):
        v=x[a:a+96]
        r=np.sort((((v[:,j]-v[:,i]+8192)%16384)-8192)*77/(j-i),axis=1)
        mid=lambda u:(r[:,1579+u]+r[:,1580+u])/2
        parts.append(np.stack([mid(0),np.maximum(abs(mid(-79)),abs(mid(79)))],1))
    out['pair']=np.vstack(parts).T
    return out
def calibrate():
    if not Path('dev_full.npy').exists():plant.run('dev')
    assert not np.any(o.labels('dev'))
    caps={};dev={}
    for j,reg in zip(jitters,['nominal','50us','100us']):
        for m,(s,e) in scores(o.angle('dev',14,j,200,None,True)).items():
            dev[f'{j}_{m}']=np.stack([s,e],1)
            for policy,r in [('clean',abs(s)),('protected',e)]:
                if m=='all' and policy=='protected':continue
                q=o.rank(r)
                if (m in ['six','split'] and policy=='protected') or (m=='all' and policy=='clean'):
                    assert abs(q-json.load(open('limits.json'))['phase'][reg][m])<1e-10
                caps[f'{j}_{policy}_{m}']=[q,int((r>q).sum()),int((abs(s)>q).sum())]
    np.savez_compressed('development.npz',**dev)
    Path('cuts.json').write_text(json.dumps(caps,indent=2)+'\n')
    with open('frozen.sha256','w') as f:
        for fn in ['study.py','plant.py','phase.cpp','generate.py','observe.py','protocol.md','cuts.json','limits.json']:
            print(hashlib.sha256(Path(fn).read_bytes()).hexdigest(),fn,sep='  ',file=f)
def trial(tag):
    for line in Path('frozen.sha256').read_text().splitlines():
        h,fn=line.split();assert hashlib.sha256(Path(fn).read_bytes()).hexdigest()==h
    p,s,k,law=seeds[tag];plant.splits[tag]=(p,9600,law,False);o.seeds[tag]=s
    plant.run(tag)
    d=o.labels(tag)
    assert set(np.unique(abs(d)))=={0,5,10,15,25,40,50,75}
    out={'gap':d}
    for j in jitters:
        y=o.angle(tag,14,j,200,None,True)
        if j==10:np.savez_compressed(tag+'_codes.npz',codes=y.astype('u2'))
        fault=np.random.default_rng(k).integers(0,80,len(y))
        for state in ['normal','fault']:
            if state=='fault':
                y[np.arange(len(y)),0,fault,0]=(y[np.arange(len(y)),0,fault,0]+4096)%16384
            for m,(v,e) in scores(y).items():
                out[f'{j}_{state}_{m}']=v
    np.savez_compressed(tag+'_scores.npz',**out)
def tally():
    rows=[];paired=[]
    cuts=json.load(open('cuts.json'))
    with np.load('development.npz') as dev:
        for k,(q,n,clean) in cuts.items():
            j,pol,m=k.split('_');s,e=dev[j+'_'+m].T
            r=abs(s) if pol=='clean' else e
            assert q==np.sort(r)[-80] and n==np.count_nonzero(r>q)<=79 and clean==np.count_nonzero(abs(s)>q)
    for tag in seeds:
        a=np.load(tag+'_scores.npz');d=a['gap']
        for j in jitters:
            for cal in sorted({10,j}):
                for state in ['normal','fault']:
                    for policy in ['clean','protected']:
                        votes={}
                        for m in keys:
                            key=f'{cal}_{policy}_{m}'
                            if key not in cuts:continue
                            q,n,clean=cuts[key]
                            s=a[f'{j}_{state}_{m}']; v=np.sign(s)*(abs(s)>q);votes[m]=v
                            res=[np.count_nonzero((abs(d)==g)&(v*d>0)) for g in [5,10,15,25,40,50,75]]
                            wrong=np.count_nonzero(v*d<0);null=np.count_nonzero((v!=0)&(d==0))
                            abstain=np.count_nonzero((v==0)&(d!=0))
                            assert sum(res)+wrong+abstain==8400
                            rows.append([tag,j,cal,state,policy,m,q,n,clean,*res,sum(res),wrong,abstain,null])
                        for g in [0,5,10,15]:
                            A,B=[(v*d>0 if g else v!=0) for v in (votes['split'],votes['pair'])]
                            sel=abs(d)==g
                            assert sel.sum()==1200
                            paired.append([tag,j,cal,state,policy,g,*[np.count_nonzero(sel&mask) for mask in [A&B,A&~B,B&~A,~A&~B]]])
    for name,header,values in [('results','law jitter_us calibrate_us state policy estimator threshold dev_flags dev_calls right5 right10 right15 right25 right40 right50 right75 right wrong abstain tie_calls',rows),('paired','law jitter_us calibrate_us state policy gap_K both split_only pair_only neither',paired)]:
        with open(name+'.csv','w',newline='') as fp:
            w=csv.writer(fp);w.writerow(header.split());w.writerows(values)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='calibrate':calibrate()
        elif arg=='tally':tally()
        else:trial(arg)
