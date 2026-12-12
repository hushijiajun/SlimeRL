import importlib.util,json,os
from pathlib import Path
from types import SimpleNamespace
import pytest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('objective_chunk_sweep',ROOT/'tools/objective_chunk_sweep.py');sweep=importlib.util.module_from_spec(spec);spec.loader.exec_module(sweep)

def test_plan_preserves_restore_paths_and_environment(tmp_path,monkeypatch):
    monkeypatch.setenv('SLIMERL_ASYNC_CASE','unrelated_async_s1');monkeypatch.setenv('SLIMERL_OBJECTIVE_CHUNK_BLOCKS','8')
    items=sweep.plans(tmp_path/'load',tmp_path/'draft',tmp_path/'input',tmp_path/'out',128,20,2)
    assert [r['chunk'] for r in items]==[4,8,16,4,8,16]
    assert len({r['result'] for r in items})==6
    for r in items:
        a=r['argv'];assert a[a.index('--load')+1]==str(tmp_path/'load')
        assert not any(v in a for v in ['--no-load-optim','--no-load-rng','--finetune','--override-opt-param-scheduler'])
    assert os.environ['SLIMERL_ASYNC_CASE']=='unrelated_async_s1'
    assert os.environ['SLIMERL_OBJECTIVE_CHUNK_BLOCKS']=='8'
    assert not (tmp_path/'out').exists()

def test_busy_ray_refuses_before_gpu_query(monkeypatch):
    monkeypatch.setattr(sweep.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=0))
    monkeypatch.setattr(sweep.subprocess,'check_output',lambda *a,**k:pytest.fail('must refuse before GPU query'))
    with pytest.raises(RuntimeError,match='Ray is running'):sweep.require_idle(['0','1','2','3'])

def test_busy_gpu_refuses(monkeypatch):
    monkeypatch.setattr(sweep.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=1))
    monkeypatch.setattr(sweep.subprocess,'check_output',lambda *a,**k:'100')
    with pytest.raises(RuntimeError,match='busy'):sweep.require_idle(['0','1','2','3'])

def test_summary_rejects_different_input_schedule(tmp_path):
    plan=[]
    for chunk in [4,8,16]:
        rows=[dict(rank=i,schedule_sha256='same' if chunk!=16 else 'different',loaded_iteration=127,restored_scheduler_steps=262144,telemetry={'amp_overflow':False,'update_successful':True},grad_norm=1.,step_wall_s=2.,peak_allocated_mib=1.,peak_reserved_mib=2.,losses={'dflash_loss':3.}) for i in range(4)]
        p=tmp_path/f'{chunk}.json';p.write_text(json.dumps({'status':'PASS','input':'same','global_samples':20,'global_tokens':100,'rows':rows}))
        plan.append({'chunk':chunk,'repeat':1,'result':str(p)})
    with pytest.raises(ValueError,match='differs'):sweep.summarize(plan,tmp_path)
    assert not (tmp_path/'summary.csv').exists()
