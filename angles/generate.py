"""Matched nonlinear counterfactuals: query Q, near tie I, two swapped starts A,B and second near tie."""
from pathlib import Path
import numpy as np, subprocess, tempfile, os
os.chdir(Path(__file__).resolve().parent)
def generate(seed,n,mode,dev=False,stress=False):
    rng=np.random.default_rng(seed)
    def u(k=1):return rng.uniform(-1,1,(n,k))
    D=np.zeros((n,1))
    if not dev:
        D[:,0]=rng.permutation(np.repeat([0,0,5,-5,10,-10,15,-15,25,-25,40,-40,50,-50,75,-75],n//16))
    K=np.array([219669,219669,329503,329503])*(1+.06*u(4))
    g=1+.04*u(2);tau=.25*(1+.03*u(2));lag=.003+.002*u(2);p=.012*u(2)
    c=3937.5*(1+.12*u(4));mu=.75+.06*u();v=20+.8*u()
    mid=475+5*u()
    q=475+20*u()+D*np.array([.5,-.5])
    tie=475+5*u()+u()*np.array([1.,-1.])
    second=475+5*u()+u()*np.array([1.,-1.])
    left=mid+np.array([12.5,-12.5])
    right=left[:,::-1]+(.5 if not stress else 4.)*u(2)
    pars=[]
    for a in [q,tie,left,right,second]:
        pars.append(np.hstack([np.full((n,1),mode),v+.15*u(),.0005*u(),mu,
                  K*(1+.003*u(4)),g+.002*u(2),tau+.0005*u(2),lag+.00015*u(2),
                  p+.0005*u(2),c,a,475+40*u(2),475+15*u(4)]))
    return np.stack(pars,1),rng

def simulate(pars,exe,m=10):
    with tempfile.TemporaryFile() as f:
        np.savetxt(f,pars.reshape(-1,28),fmt='%.17g');f.seek(0)
        res=subprocess.run([exe,str(m)],stdin=f,capture_output=True,check=True)
    return np.frombuffer(res.stdout,dtype=np.float64).reshape(len(pars),5,151,2)
def sense(clean,rng):
    o=clean.copy()
    o[:,:,1:]+=rng.uniform(0,.2,(len(o),5,1,2))*(clean[:,:,:-1]-clean[:,:,1:])
    return o+rng.uniform(-.005,.005,(len(o),1,1,2))+rng.normal(0,.012,o.shape)

