#!/usr/bin/env python3
"""Import model and prompt assets from an existing experiment installation."""
from pathlib import Path
import argparse,subprocess,os,json
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('source_root',type=Path);p.add_argument('--link',action='store_true',help='Use explicit read-only input symlinks on the same pod, instead of independent copies');a=p.parse_args();src=a.source_root.resolve()
rels=['checkpoints/fresh_comparison/qwen3_8b_official_dflash/Qwen3-8B','checkpoints/fresh_comparison/qwen3_8b_official_dflash/Qwen3-8B-DFlash-b16','data/processed/formal/dapo_math_17k_official_index_view.jsonl']
rows=[]
for rel in rels:
 s=src/rel;d=ROOT/rel
 if not s.exists():raise SystemExit('Missing source asset: '+str(s))
 d.parent.mkdir(parents=True,exist_ok=True)
 if d.exists() or d.is_symlink():raise SystemExit('Refusing existing asset: '+str(d))
 if a.link:d.symlink_to(s,target_is_directory=s.is_dir())
 elif s.is_dir():
  d.mkdir();subprocess.run(['rsync','-a','--copy-links','--bwlimit=50000',str(s)+'/',str(d)+'/'],check=True)
 else:subprocess.run(['cp','--reflink=auto',str(s),str(d)],check=True)
 rows.append({'destination':rel,'mode':'input_symlink' if a.link else 'independent_copy'})
(ROOT/'local').mkdir(exist_ok=True);(ROOT/'local/assets-import.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))
