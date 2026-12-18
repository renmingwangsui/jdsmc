"""Fetch the listed public Calibration inputs without login. Supply a fresh directory."""
from pathlib import Path
from urllib.parse import quote
import csv,sys,hashlib,concurrent.futures,subprocess,time
base='https://raw.githubusercontent.com/i2Nav-WHU/IMU-Array/d99396149a03cf1d4cf400313a8fadd407d1547a/Calibration/'
dest=Path(sys.argv[1])
def get(row):
 name=row['name'];assert '..'not in name and not name.startswith('/')
 p=dest/name;p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists():
  tmp=p.with_suffix(p.suffix+'.part')
  assert not tmp.exists()
  subprocess.run(['curl','-fLsS','--retry','2','--max-time','150',base+quote(name),'-o',str(tmp)],check=True)
  assert hashlib.sha256(tmp.read_bytes()).hexdigest()==row['sha256']
  tmp.replace(p)
 assert p.stat().st_size==int(row['bytes']) and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
 print('OK',name,flush=True)
with (Path(__file__).parent/'inputs.csv').open()as f:files=list(csv.DictReader(f))
with concurrent.futures.ThreadPoolExecutor(4)as pool:list(pool.map(get,files))
