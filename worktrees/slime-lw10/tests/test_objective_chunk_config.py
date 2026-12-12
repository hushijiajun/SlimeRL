import ast
import json
from pathlib import Path
import subprocess
import sys
import pytest
from async_s1 import config
ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('chunk',[4,8,16,32])
def test_candidate_only_changes_chunk_and_isolated_paths(monkeypatch,chunk):
    monkeypatch.delenv('SLIMERL_ASYNC_CASE',raising=False)
    monkeypatch.setenv('SLIMERL_OBJECTIVE_CHUNK_BLOCKS',str(chunk))
    args=config.build_args(128)
    assert args[args.index('--online-dflash-objective-chunk-blocks')+1]==str(chunk)
    assert f'_oc{chunk}_' in config.paths()['case']
    base=json.loads(config.BASELINE.read_text())
    allowed={'--hf-checkpoint','--load','--save','--save-hf','--dump-details','--start-rollout-id','--online-dflash-model-path','--sglang-speculative-draft-model-path','--online-dflash-objective-chunk-blocks'}
    assert len(base)==len(args)
    assert all(base[i-1] in allowed for i,(a,b) in enumerate(zip(base,args)) if a!=b)
    for k,v in [('--online-dflash-forward-chunk-blocks','32'),('--online-dflash-num-anchors','64'),('--online-dflash-loss-weight','10.0')]:assert args[args.index(k)+1]==v

@pytest.mark.parametrize('value',['0','3','64','abc'])
def test_invalid_chunk_refused(monkeypatch,value):
    monkeypatch.setenv('SLIMERL_OBJECTIVE_CHUNK_BLOCKS',value)
    with pytest.raises(ValueError):config.build_args(128)

def test_cannot_reuse_other_chunk_directory(monkeypatch):
    monkeypatch.setenv('SLIMERL_OBJECTIVE_CHUNK_BLOCKS','8')
    with pytest.raises(ValueError):config.build_args(128,'experiment_oc4_bgverify_async_s1')

@pytest.mark.parametrize('chunk',[4,8,16,32])
def test_manifest_contract_records_selected_chunk(monkeypatch,chunk):
    monkeypatch.setenv('SLIMERL_OBJECTIVE_CHUNK_BLOCKS',str(chunk))
    tree=ast.parse((ROOT/'tools/joint_dflash_lw10_async_s1.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='contract')
    ns={'base_contract':lambda:{'chunks':{'forward':32,'objective':4,'forward_activation_checkpoint':True}},'selected_objective_chunk_blocks':lambda:chunk}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'contract','exec'),ns)
    assert ns['contract']()['chunks']['objective']==chunk
