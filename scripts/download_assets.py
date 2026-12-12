#!/usr/bin/env python3
"""Download exact model revisions and reconstruct the frozen DAPO prompt view."""
from pathlib import Path
import argparse,hashlib,json,os,sys
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--models',action='store_true');p.add_argument('--data',action='store_true');a=p.parse_args()
if not (a.models or a.data):p.error('Select --models and/or --data')
os.environ['HF_HUB_OFFLINE']='0';os.environ['TRANSFORMERS_OFFLINE']='0'
from huggingface_hub import hf_hub_download

def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as fp:
  for b in iter(lambda:fp.read(8<<20),b''):h.update(b)
 return h.hexdigest()
if a.models:
 for m in json.loads((ROOT/'provenance/models.json').read_text())['models']:
  for row in m['files']:
   f=hf_hub_download(m['repo'],row['path'],revision=row['revision'],local_dir=ROOT/m['destination'])
   if digest(f)!=row['sha256']:raise RuntimeError('Model hash mismatch: '+row['path'])
  print('Verified',m['repo'])
if a.data:
 manifest=json.loads((ROOT/'provenance/dapo_math_17k_official_index_view.manifest.json').read_text())
 # Original public DAPO dataset, pinned to the source manifest revision.
 f=hf_hub_download('BytedTsinghua-SIA/DAPO-Math-17k','data/dapo-math-17k.parquet',repo_type='dataset',revision=manifest['source_revision'],local_dir=ROOT/'data/raw/DAPO-Math-17k')
 if digest(f)!=manifest['source_sha256']:raise RuntimeError('Raw parquet hash mismatch')
 sys.path.insert(0,str(ROOT/'scripts'))
 from frozen_dflash_formal import create_logical_view
 out=ROOT/'data/processed/formal/dapo_math_17k_official_index_view.jsonl'
 result=create_logical_view(f,out,out.with_suffix('.manifest.json'),manifest['source_revision'])
 if result['output_sha256']!=manifest['output_sha256']:raise RuntimeError('Converted prompt view hash mismatch')
 print('Verified prompt view:',result['logical_rows'],'rows')
