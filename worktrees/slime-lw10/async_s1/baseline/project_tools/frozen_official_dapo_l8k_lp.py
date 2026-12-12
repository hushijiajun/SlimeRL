"""Frozen official DAPO parser plus the audited 8192/1024/0.5 overlong penalty."""
import importlib.util
from pathlib import Path

_OFFICIAL=__import__("slimerl_paths").root_path('upstream/verl-dapo-reproduction/verl/utils/reward_score/math_dapo.py')
_spec=importlib.util.spec_from_file_location("formal_frozen_math_dapo",_OFFICIAL)
_module=importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_module)

def length_penalty(length,max_length=8192,buffer_length=1024,alpha=0.5):
 expected=max_length-buffer_length
 return -float(alpha)*min(1.0,max(0.0,(int(length)-expected)/float(buffer_length)))

def _score(sample):
 result=_module.compute_score(sample.response,str(sample.label))
 raw=float(result["score"] if isinstance(result,dict) else result)
 penalty=length_penalty(sample.response_length)
 if isinstance(sample.metadata,dict):
  sample.metadata["raw_reward"]=raw
  sample.metadata["overlong_penalty"]=penalty
  sample.metadata["shaped_reward"]=raw+penalty
 return raw+penalty

async def compute_reward(args,sample_or_samples,**kwargs):
 del args,kwargs
 if isinstance(sample_or_samples,list): return [_score(s) for s in sample_or_samples]
 return _score(sample_or_samples)
