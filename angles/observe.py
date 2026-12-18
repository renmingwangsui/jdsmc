"""Offline observation models. Each method sees either rate or phase, never both."""
import numpy as np
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
seeds={'learn':7931,'pilot':7932,'dev':7933,'test':7934}
regimes={'0':0.,'50':.5,'80':.8,'95':.95,'90':.9,'switch':'switch','reverse':'reverse'}
def noise(tag,r):
    x=np.load(tag+'_full.npy',mmap_mode='r')
    n=len(x); rng=np.random.default_rng(seeds[tag])
    ef=rng.standard_normal((n,3,121,2))*.012
    for k in range(1,121):
        if r=='tail':a=.95 if k>=101 else 0.
        elif r=='switch':a=.95 if k>=81 else 0.
        elif r=='reverse':a=.95 if k<81 else 0.
        else:a=r
        ef[:,:,k,:]=ef[:,:,k-1,:]*a+np.sqrt(1-a*a)*ef[:,:,k,:]
    return ef
def rate(tag,r):
    m=np.load(tag+'_full.npy',mmap_mode='r')[:,:,:,:2]
    rng=np.random.default_rng(10000+seeds[tag])
    a=m[:,:,41:121]+rng.uniform(0,.2,(len(m),3,1,2))*(m[:,:,40:120]-m[:,:,41:121])
    a+=rng.uniform(-.005,.005,(len(m),1,1,2))
    return np.rint(100*(a+noise(tag,r)[:,:,41:121])).astype('i4')
def contrast(y):
    a=y[:,:,:,0]-y[:,:,:,1]
    return 2*a[:,0]-a[:,1]-a[:,2]
def measures(y):
    x=np.sort(contrast(y),axis=1)
    t=x[:,1:-1].sum(1)
    e=np.maximum(abs(x[:,:-2].sum(1)),abs(x[:,2:].sum(1)))
    v=np.diff(y,2,axis=2).astype('f8')
    a=np.sort((v*v).mean(2).reshape(len(y),6),axis=1)
    return t,e,a[:,2],a[:,3]
def angle(tag,bits=14,jitter=10,ecc=200,integrated=None,lag=False):
    # Random initial orientation. Independent phase sampling; error parameters in us, microradians.
    m=np.load(tag+'_full.npy',mmap_mode='r')
    n=len(m)
    rng=np.random.default_rng(20000+seeds[tag])
    theta=m[:,:,41:121,2:].copy()
    if integrated is not None:
        b=noise(tag,integrated)
        theta+=np.cumsum(.0025*(b[:,:,1:]+b[:,:,:-1]),axis=2)[:,:,40:120]
    theta+=rng.uniform(0,2*np.pi,(n,3,1,2))
    dt=rng.uniform(-1.,1.,theta.shape)*(jitter/1e6)
    if lag:dt-=np.random.default_rng(10000+seeds[tag]).uniform(0,.001,(n,3,1,2))
    theta+=m[:,:,41:121,:2]*dt
    theta+=(ecc/1e6)*np.sin(theta+rng.uniform(0,2*np.pi,(1,1,1,2))) # same wheel phase within split
    return (np.rint(theta*((2**bits)/(2*np.pi))).astype('i4')%(2**bits))
def phase_scores(y,bits):
    N=2**bits
    x=contrast(y)
    z=(x[:,77:]-x[:,:3]+N//2)%N-N//2
    sparse=np.median(z,axis=1)
    u=np.cumsum((np.diff(x,axis=1)+N//2)%N-N//2,axis=1)
    u=np.column_stack((np.zeros(len(y)),u))
    t=np.arange(80)-39.5
    ols=(u@t)*77/(t@t)
    # Each subgrid is unwrapped independently to localize one replacement.
    slopes=[]
    for j in range(3):
        h=x[:,j::3]
        v=np.cumsum((np.diff(h,axis=1)+N//2)%N-N//2,axis=1)
        q=np.arange(h.shape[1])*3.;q-=q.mean()
        slopes.append((v@q[1:])*77/(q@q))
    slopes=np.stack(slopes,1)
    return {'six':(sparse,abs(z).max(1)),'all':(ols,abs(ols)),'split':(np.median(slopes,1),abs(slopes).max(1))}
def labels(tag):
    a=np.load(tag+'_p.npy')
    return np.rint(a[:,0,20]-a[:,0,21]).astype(int)
def rank(v):
    k=int(len(v)*.02)
    assert k*50==len(v)
    return float(np.partition(v,-k)[-k])

