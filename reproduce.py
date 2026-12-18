"""Run from any directory with Python 3.12 and NumPy. See README.md."""
import argparse, csv, hashlib, os, shutil, subprocess, sys
from pathlib import Path

root = Path(__file__).resolve().parent
out = root / 'output'
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
def run(*args):
    subprocess.run([sys.executable,'-B',*map(str,args)],cwd=root,check=True,env=env)

def rows(f):
    with f.open(encoding='utf-8',newline='') as stream:
        return list(csv.reader(stream))

def check_yaw(counts):
    saved=rows(root/'expected/yaw.csv')
    if counts!=saved:
        raise ValueError('Yaw counts differ from expected/yaw.csv')
    for method in ('linear_cv','late'):
        for alpha in ('0.002','0.004','0.02'):
            sub=[list(map(int,r[5:])) for r in counts[1:] if r[:1]==['1'] and r[2:5]==[method,alpha,'0']]
            assert len(sub)==200
            n,null,right,wrong=sub[0]
            print(method, alpha, 'reference coverage and accuracy (%)',
                  round(50*(right+wrong)/n,2),round(100*right/(right+wrong),2),
                  'shifts with <=2% null calls',sum(r[1]<=r[0]*.02 for r in sub))

def check_angle(generated):
    saved=rows(root/'expected/angles.csv')
    if generated != saved:
        raise ValueError('Angle comparison differs. Check compiler, NumPy and thresholds.')
    for r in saved[1:]:
        if r[1:3]==['10','10'] and r[4]=='clean' and r[5]!='six':
            print(r[0],r[3],r[5], 'right at 5 K, calls on ties',r[9],r[-1])

def main():
    if not __debug__: raise RuntimeError('Run without -O.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--angles',action='store_true',help='regenerate simulated wheel angles with g++')
    parser.add_argument('--whu',type=Path,help='path to WHU Calibration/ directory')
    parser.add_argument('--download',action='store_true',help='download 17 public files and run replay')
    args=parser.parse_args()
    for l in (root/'MANIFEST.sha256').read_text().splitlines():
        h,p=l.split('  ',1)
        if hashlib.sha256((root/p).read_bytes()).hexdigest()!=h:
            raise ValueError('Checksum mismatch for '+p)
    run('orders.py')
    run('intervals.py')
    if args.download or args.whu:
        raw=args.whu.resolve() if args.whu else out/'Calibration'
        if args.download: run('yaw/download.py',raw)
        run('yaw/replay.py',raw,out)
        check_yaw(rows(out/'counts.csv'))
        print('WHU replay matched all comparison rows.')
    else:
        print('Summary from archived counts. Use --download or --whu for raw replay.')
        check_yaw(rows(root/'expected/yaw.csv'))
    if args.angles:
        work=out/'angles'
        work.mkdir(parents=True,exist_ok=True)
        for p in (root/'angles').iterdir():
            if p.is_file(): shutil.copyfile(p,work/p.name)
        run(work/'study.py','calibrate','R2','R3','tally')
        check_angle(rows(work/'results.csv'))
        print('Simulated results match the saved rows.')
    else:
        print('Summary from saved simulations. Use --angles to regenerate.')
        check_angle(rows(root/'expected/angles.csv'))
if __name__=='__main__':main()
