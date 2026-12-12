#!/usr/bin/env python3
"""Read-only prerequisites; never starts/stops Ray or allocates a CUDA context."""
from pathlib import Path
import argparse,json,os,subprocess,sys,hashlib
ROOT=Path(__file__).resolve().parents[1];WT=ROOT/'worktrees/slime-lw10'
os.environ['SLIMERL_ROOT']=str(ROOT);sys.path.insert(0,str(WT))
from async_s1.config import build_args,paths
p=argparse.ArgumentParser();p.add_argument('--require-idle',action='store_true');p.add_argument('--hash-assets',action='store_true');p.add_argument('--imports',action='store_true');a=p.parse_args()
errors=[];warnings=[]
args=build_args(0);get=lambda k:args[args.index(k)+1]
expected={'--online-dflash-objective-chunk-blocks':'32','--online-dflash-forward-chunk-blocks':'32','--online-dflash-num-anchors':'64','--online-dflash-loss-weight':'10.0','--rollout-batch-size':'256','--n-samples-per-prompt':'8','--global-batch-size':'2048'}
for k,v in expected.items():
 if get(k)!=v:errors.append(f'{k}: expected {v}, got {get(k)}')
for k in ['--hf-checkpoint','--online-dflash-model-path','--prompt-data']:
 if not Path(get(k)).exists():errors.append('Missing asset: '+get(k))
for name in ['.venv-rl-sglang0518-cu130/bin/python','.runtime/cuda-13.0/bin/nvcc','worktrees/Megatron-LM-slime/megatron','upstream/SpecForge/specforge','upstream/verl-dapo-reproduction/verl/utils/reward_score/math_dapo.py']:
 if not (ROOT/name).exists():errors.append('Missing runtime/source: '+name)
# ref-load is retained for exact argv parity, but no reference actor is used at KL=0.
if not Path(get('--ref-load')).exists():warnings.append('Reference checkpoint absent; unused by this KL=0 configuration (no reference actor).')
if a.hash_assets:
 manifest=json.loads((ROOT/'provenance/models.json').read_text())
 for m in manifest['models']:
  base=ROOT/m['destination']
  for f in m['files']:
   dest=base/f['path']
   if not dest.is_file():errors.append('Missing '+str(dest));continue
   h=hashlib.sha256()
   with dest.open('rb') as fp:
    for b in iter(lambda:fp.read(8<<20),b''):h.update(b)
   if h.hexdigest()!=f['sha256']:errors.append('Hash mismatch: '+str(dest))
 d=json.loads((ROOT/'provenance/dapo_math_17k_official_index_view.manifest.json').read_text())
 fp=Path(get('--prompt-data'))
 if fp.exists() and hashlib.sha256(fp.read_bytes()).hexdigest()!=d['output_sha256']:errors.append('Prompt dataset hash mismatch')
if a.require_idle:
 if subprocess.run(['pgrep','-x','gcs_server'],stdout=subprocess.DEVNULL).returncode==0:errors.append('Existing Ray cluster: use a separate idle node')
 try:
  result=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total','--format=csv,noheader,nounits'],text=True)
  rows=[list(map(int,r.split(','))) for r in result.splitlines()]
  if len(rows)!=8:errors.append('Expected exactly 8 visible physical GPUs')
  if any(r[1]>64 for r in rows):errors.append('GPU is busy; launch refused')
  if any(r[2]<110*1024 for r in rows):warnings.append('Reference runs use 140-GiB L20X cards; lower VRAM has not been validated')
 except (FileNotFoundError,subprocess.CalledProcessError) as exc:errors.append('Cannot inspect GPUs: '+str(exc))
 if os.statvfs('/dev/shm').f_blocks*os.statvfs('/dev/shm').f_frsize<256*1024**3:errors.append('/dev/shm must be at least 256 GiB')
if a.imports and not errors:
 code="import torch,ray,transformers,sglang,slime,megatron.core,transformer_engine,apex; import specforge; import frozen_official_dapo_l8k_lp; import joint_dflash_lw10_async_s1; print('IMPORTS_OK',torch.__version__)"
 env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1'}
 result=subprocess.run([str(ROOT/'.venv-rl-sglang0518-cu130/bin/python'),'-c',code],env=env,text=True,capture_output=True)
 if result.returncode:errors.append('Import failure:\n'+result.stderr[-6000:])
 else:print(result.stdout.strip())
print(json.dumps({'root':str(ROOT),'case':paths()['case'],'status':'FAIL' if errors else 'PASS','errors':errors,'warnings':warnings},ensure_ascii=False,indent=2))
raise SystemExit(bool(errors))
