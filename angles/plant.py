"""Generate plant records, separate mechanical truth from measurement errors."""
from pathlib import Path
import numpy as np, subprocess,tempfile,hashlib,json,os,sys
root=Path(__file__).resolve().parent
from generate import generate
os.chdir(root)
splits={'learn':(43101,3200,0,False),'pilot':(43102,2400,3,False),'dev':(43103,4000,0,True),'test':(43104,9600,4,False)}
def hashb(a):return hashlib.sha256(a).hexdigest()
def run(tag):
    seed,n,mode,dev=splits[tag]
    p,rng=generate(seed,n,mode,dev)
    if tag in ['learn','pilot']:
        # Half ties and half equal magnitude, balanced small contrasts.
        g=rng.permutation(np.repeat([-5.,0.,0.,5.],n//4))
        p[:,0,20:22]=np.mean(p[:,0,20:22],axis=1,keepdims=True)+g[:,None]*np.array([.5,-.5])
    p=p[:,[0,2,3],:].copy()
    np.save(tag+'_p.npy',p)
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'exe'
        subprocess.run(['g++','-O3','-std=c++17','phase.cpp','-o',exe],check=True)
        def sim(par,h):
            with tempfile.TemporaryFile() as f:
                np.savetxt(f,par.reshape(-1,28),fmt='%.17g');f.seek(0)
                b=subprocess.run([exe,str(h)],stdin=f,capture_output=True,check=True).stdout
            return np.frombuffer(b,dtype='f8').reshape(len(par),3,121,4)
        x=sim(p,10)
        d=abs(x[:48]-sim(p[:48],20)).max((0,1,2)).tolist()
        j=dict(seed=seed,shape=list(p.shape),law=mode,half_step_max=d,compiler=subprocess.check_output(['g++','--version']).decode().splitlines()[0],binary=hashb(exe.read_bytes()),source=hashb(Path('phase.cpp').read_bytes()),input=hashb(p.tobytes()),raw=hashb(x.tobytes()))
    np.save(tag+'_full.npy',x)
    Path(tag+'_run.json').write_text(json.dumps(j,indent=2)+'\n')
    print(tag,d)
