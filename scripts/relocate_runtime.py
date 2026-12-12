#!/usr/bin/env python3
"""Repair copied venv/Python links and entrypoints without touching the source."""
from pathlib import Path
import argparse,json,os,re
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--from-root',action='append',default=['/root/hujiajun/SlimeRL']);a=p.parse_args()
venv=ROOT/'.venv-rl-sglang0518-cu130';runtime=ROOT/'.runtime';changed=[]
assert venv.is_dir() and (runtime/'python').is_dir(), 'Import the environment payload first'
old_roots=list(dict.fromkeys(a.from_root+['/root/hujiajun/SlimeRL_Github']))
old_roots.sort(key=len,reverse=True)
def rewrite(s):
 for old in old_roots:
  if old!=str(ROOT):s=s.replace(old+'/',str(ROOT)+'/').replace('= '+old+'\n','= '+str(ROOT)+'\n')
 return s
for base in [venv,runtime/'python',runtime/'cuda-13.0']:
 for parent,dirs,files in os.walk(base,followlinks=False):
  for name in dirs+files:
   f=Path(parent)/name
   if f.is_symlink():
    old=os.readlink(f);new=rewrite(old)
    if old!=new:
     f.unlink();f.symlink_to(new);changed.append(str(f.relative_to(ROOT)))
  for name in files:
   f=Path(parent)/name
   if f.is_symlink() or not f.is_file():continue
   selected=(f.parent==venv/'bin' or f.name=='pyvenv.cfg' or f.suffix in ['.pth','.egg-link'] or f.name.startswith('__editable___') or f.name=='direct_url.json')
   if not selected or f.stat().st_size>2*1024*1024:continue
   try:old=f.read_text()
   except UnicodeError:continue
   new=rewrite(old)
   # The original editable slime install points to upstream/slime; use the delivered working copy.
   new=new.replace(str(ROOT)+'/upstream/slime',str(ROOT)+'/worktrees/slime-lw10')
   if old!=new:f.write_text(new);changed.append(str(f.relative_to(ROOT)))
for f in (venv/'bin').glob('python*'):
 if f.is_symlink() and not f.exists():raise RuntimeError('Broken Python link: '+str(f))
(ROOT/'local').mkdir(exist_ok=True)
(ROOT/'local/runtime-relocation.json').write_text(json.dumps({'root':str(ROOT),'changed_files':changed},indent=2)+'\n')
print('Relocated runtime:',len(changed),'files/links')
