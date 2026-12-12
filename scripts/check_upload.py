#!/usr/bin/env python3
from pathlib import Path
import subprocess,re
ROOT=Path(__file__).resolve().parents[1]
files=subprocess.check_output(['git','-C',str(ROOT),'ls-files','-z']).decode().split('\0')
for name in filter(None,files):
 p=Path(name)
 assert p.parts[0] not in ['local','.runtime','.venv-rl-sglang0518-cu130','checkpoints','data','outputs','logs','run','reports'],name
 b=(ROOT/p).read_bytes();assert len(b)<100*1024*1024,name
 for pattern in [rb'gh[pousr]_[A-Za-z0-9]{36,}',rb'github_pat_[A-Za-z0-9_]{30,}',rb'AKIA[0-9A-Z]{16}',rb'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----']:
  assert not re.search(pattern,b),'Credential pattern in '+name
print('PASS: Git payload excludes runtime, inputs, logs and credential patterns')
