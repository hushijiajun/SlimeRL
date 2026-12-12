import json
from pathlib import Path
import pytest
from async_s1.config import BASELINE, DEFAULT_CASE, build_args, paths


def test_only_storage_and_resume_arguments_change():
    base=json.loads(BASELINE.read_text())
    allowed={'--hf-checkpoint','--load','--save','--save-hf','--dump-details','--start-rollout-id','--online-dflash-model-path','--sglang-speculative-draft-model-path'}
    for start in (0,96,131):
        new=build_args(start)
        assert len(base)==len(new)
        for i,(old,value) in enumerate(zip(base,new)):
            if old!=value:
                assert base[i-1] in allowed
        assert new[new.index('--online-dflash-loss-weight')+1]=='10.0'
        assert new[new.index('--start-rollout-id')+1]==str(start)
        for key in ['--save','--save-hf','--dump-details']:
            assert DEFAULT_CASE in new[new.index(key)+1]


@pytest.mark.parametrize('case',['original_sync_case','../escape_async_s1','/tmp/escape_async_s1'])
def test_refuse_case_that_can_write_into_synchronous_run(case):
    with pytest.raises(ValueError):
        paths(case)


@pytest.mark.parametrize('ray_running,gpu_memory,expected',[(True,0,5),(False,100,6)])
def test_launcher_refuses_busy_machine_before_any_ray_action(tmp_path,ray_running,gpu_memory,expected):
    import os
    import subprocess
    marker=tmp_path/'ray-was-invoked'
    programs={'pgrep':f'exit {0 if ray_running else 1}',
              'nvidia-smi':f'echo {gpu_memory}',
              'ray':f'touch "{marker}"; exit 99'}
    for name,body in programs.items():
        p=tmp_path/name;p.write_text('#!/bin/sh\n'+body+'\n');p.chmod(0o755)
    script=Path(__file__).resolve().parents[1]/'async_s1/run.sh'
    env={**os.environ,'PATH':str(tmp_path)+':/usr/bin:/bin'}
    result=subprocess.run(['bash',str(script),'start'],env=env,capture_output=True,text=True)
    assert result.returncode==expected,result.stderr
    assert not marker.exists()
