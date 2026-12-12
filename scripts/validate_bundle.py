#!/usr/bin/env python3
"""Check semantic argv parity, frozen loss files and relocatable config without GPUs."""
from pathlib import Path
import hashlib,importlib,json,os,sys,tempfile,subprocess
ROOT=Path(__file__).resolve().parents[1];WT=ROOT/'worktrees/slime-lw10'
sys.path.insert(0,str(WT));os.environ['SLIMERL_ROOT']=str(ROOT);os.environ['SLIMERL_OBJECTIVE_CHUNK_BLOCKS']='32'
from async_s1.config import build_args
original=json.loads((ROOT/'provenance/original_launch_args.json').read_text())['argv']
expected=[s.replace('/root/hujiajun/SlimeRL/',str(ROOT)+'/') for s in original]
assert build_args(0)==expected,'Packaged A0 argv differs from original'
other='/tmp/slimerl-relocation-contract-test'
env={**os.environ,'SLIMERL_ROOT':other,'PYTHONPATH':str(WT)}
p=subprocess.run([sys.executable,'-m','async_s1.config'],env=env,text=True,capture_output=True,check=True)
x=json.loads(p.stdout);assert x['paths']['out'].startswith(other+'/')
assert all('/root/hujiajun/SlimeRL/' not in s for s in x['argv'])
manifest=json.loads((ROOT/'provenance/core_sha256.json').read_text())
for row in manifest:
 f=ROOT/row['path'];assert hashlib.sha256(f.read_bytes()).hexdigest()==row['sha256'],row['path']
print('PASS: original A0 argv parity, arbitrary-root relocation, unchanged loss/pipeline core')
