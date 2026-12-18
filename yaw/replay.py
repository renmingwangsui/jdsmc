"""Reproduce the nine-report comparison using public WHU calibration files."""
import hashlib, csv, sys
from pathlib import Path
import numpy as np
base = Path(__file__).resolve().parent

def prepare(raw):
    with (base/'inputs.csv').open() as f:
        names = list(csv.DictReader(f))
    for row in names:
        p = raw/row['name']
        if hashlib.sha256(p.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(str(p))
    files = sorted(raw.glob('Group1CompendatedData/*.bin'))
    assert len(files)==16
    z = np.stack([np.fromfile(f,'<f8').reshape(-1,7)[:,3] for f in files]).mean(0)*(np.pi/180)*1e6
    ref = np.fromfile(raw/'Group1_ref_data.bin','<f8').reshape(-1,7)
    zero = (ref[:,1:4]==0).all(1)
    edges = np.where(np.diff(np.r_[0,zero,0]))[0].reshape(-1,2)
    runs = [np.arange(a,b-200,200) for a,b in edges]
    assert len(runs)==13 and sum(map(len,runs))==1479
    return z,runs

def datum(i):
    l=(i-2.5)/1000
    h=l+.006
    high,low=np.exp(-3.018*l),np.exp(-3.175*h)
    a=(high+low)/2
    u=500*(high-low)+2+(abs(i-129.5)+3)/40
    if i<200:
        return a,u+5.537,0.
    k=3.175
    r=1/.2625
    y=l-.14311
    J=.98*(.925/.9)*6178.189*((1-np.exp(-k*y))/k-(np.exp(-k*y)-np.exp(-r*y))/(r-k)-(1-np.exp(-r*.16))/363)
    return a,u,22.218*.0899*J-75.177
def probe():
 t=np.array([[6,136,286],[11,131,291],[16,126,296]])
 A,U,L=np.array([[x for x in datum(int(i))]for i in t.flat]).T
 u=U+1.2
 s=np.ceil(L*1e3)/1e3
 # Weight vectors for the three disjoint contrasts.
 a,b,c=A.reshape(3,3).T; r=(b-c)/(a-b)
 W=np.stack([r,-1-r,np.ones(3)],axis=1)
 mid=(L[2::3]+97.258)/2
 assert np.all((L[2::3]-97.258)/2>(abs(W)*u.reshape(3,3)).sum(1))
 X=np.stack([np.ones(9),A,s],axis=1)
 g=np.linalg.lstsq(X.T,[0.,0.,1.],rcond=None)[0]
 assert np.max(abs(g@X-[0,0,1]))<1e-9
 return ((t.flatten()-1)//5),A,u,s,W,mid,g
idx,A,u,s,W,mid,g=probe()
# Shared feasibility by elimination, with one deletion. For ambiguous floating
# point boundaries a near-equality check would stop the program.
def valid(Z,J,del1):
 a=A[J];v=u[J];p=(s[J]>0);Y=Z[:,J]
 L=Y-v-3000*p;R=Y+v+97.258*p
 n=len(a);i,j=np.where(a[:,None]>a[None,:])
 l=(L[:,i]-R[:,j])/(a[i]-a[j]);h=(R[:,i]-L[:,j])/(a[i]-a[j])
 def ok(mask):
  gap=np.minimum(1000,h[:,mask].min(1))-np.maximum(-1000,l[:,mask].max(1))
  assert not (abs(gap)<1e-7).any()
  return gap>=0
 if del1:return np.logical_or.reduce([ok((i!=k)&(j!=k))for k in range(n)])
 return ok(i!=j)
def vote(y):return (np.sum(y==1,axis=1)>=2)*1-(np.sum(y==-1,axis=1)>=2)
def decide(Y):
 z=Y.reshape(-1,3,3)
 h=np.sum(z*W[None,:,:],axis=2)/mid
 m=np.median(h,axis=1)
 v=Y@g
 N=len(m)//3
 def calls(x,a):
  assert np.min(abs(abs(x)-a))>1e-10
  return (x>a)*1-(x< -a)
 def oracle(x):
  a=np.sort(abs(x[:N]).reshape(1,-1),axis=1)[:,::-1][:,(N)//50]
  a=np.tile(np.repeat(a,N),3)
  return (x>a)*1-(x< -a)
 def strip(j,drop):
  r=valid(Y,j,drop);l=valid(-Y,j,drop)
  return r*1-l,~(r|l)
 a,I=strip(np.arange(9),True)
 q=vote(np.stack([strip(np.arange(3*k,3*k+3),False)[0]for k in range(3)],axis=1))
 for name,pred in [('linear',calls(v,.5)),('median',calls(m,1.)),('strip_vote',q),('joint',a),('linear_post',oracle(v)),('median_post',oracle(m)),('withhold',np.zeros(len(m),int))]:
  null,pos,neg=pred.reshape(3,-1)
  mat=lambda x:x.reshape(-1,N)
  yield name, np.stack([mat(null!=0).sum(1),mat(pos==1).sum(1)+mat(neg==-1).sum(1),mat(pos==-1).sum(1)+mat(neg==1).sum(1),mat(pos==0).sum(1)+mat(neg==0).sum(1),mat(I[N:]).reshape(2,1,-1).sum((0,2)) if name=='joint' else np.full(1,-1)],axis=1)

def blocks(runs,m):
    x = np.vstack([y[:len(y)//m*m].reshape(-1,m) for y in runs])
    ids = np.repeat(range(len(runs)),[len(y)//m for y in runs])
    return x,ids

def heldout(Z,ids,w,rate,B):
    # Score in units of the imposed response. No direction labels enter calibration.
    if w[0]==0:
        units=np.rint(1000*Z).astype(np.int64)
        y=(units[:,2::3]-units[:,1::3]).sum(1)/806206
    else:
        y=Z@w
    T = np.empty(len(y))
    for k in np.unique(ids):
        q = np.sort(abs(y[ids!=k]))[::-1]
        T[ids==k] = q[int(rate*len(q))]
    d = abs(w@A)*B
    # threshold T+d, worst-case remaining perturbation +/-d
    hit = (y+1>T+2*d).astype(int)+(1-y>T+2*d)
    wrong = (1+y< -T).astype(int)+(1-y< -T)
    null = abs(y)>T
    return [len(y),int(null.sum()),int(hit.sum()),int(wrong.sum())]

def compare(raw,out,shifts):
    z,runs=prepare(raw)
    out.mkdir(parents=True,exist_ok=True)
    late=np.tile([0.,-1.,1.],3)/s.sum()
    print('initial-rate sensitivity',late@A,'linear',g@A)
    assert np.allclose(late@s,1.) and abs(late.sum())<1e-12
    rows=[]
    for m in (1,8,32):
        x,ids=blocks(runs,m)
        for j in range(shifts):
            Z=np.rint(z[x[:,:,None]+j+idx].mean(1)*1000)/1000
            if j==0:
                stack=Z
                for name,c in decide(np.vstack((stack,stack+s,stack-s))):
                    print('original',m,name,*c[0])
                    rows.append([m,j,name,'original',0,len(x),*c[0,:3]])
            for rate in (.002,.004,.02):
                for label,w,B in [('linear_cv',g,0),('late',late,0),('late',late,100),('late',late,1000)]:
                    res=heldout(Z,ids,w,rate,B)
                    rows.append([m,j,label,rate,B,*res])
                    if j==0: print(m,j,label,rate,B,*res)
    with (out/'counts.csv').open('w',newline='') as f:
        a=csv.writer(f)
        a.writerow('M shift method calibration B groups null_upper correct_lower wrong_upper'.split())
        a.writerows(rows)
if __name__=='__main__':
    compare(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 200)
