"""Exercise real driver classes/functions; fake only Ray/model GPU operations."""
import ast
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from async_s1.background_commit import BackgroundCommit, verify_checkpoint
from async_s1.pipeline import run_pipeline
from async_s1.state import save_batch,sha256
from slime.backends.megatron_utils.online_dflash_joint.pair_transaction import PairTransaction,atomic_write_json

ROOT=Path(__file__).resolve().parents[1]

def definitions(path,names,namespace):
    tree=ast.parse(path.read_text())
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)


@pytest.mark.parametrize('kind',['lw10','frozen'])
@pytest.mark.parametrize('hash_fails',[False,True])
def test_real_driver_overlaps_hashing_preserves_cursor_and_drains(tmp_path,kind,hash_fails):
    out,report=tmp_path/'out',tmp_path/'report';out.mkdir();report.mkdir()
    state=report/('joint_state' if kind=='lw10' else 'actor_state')
    pointer='pair' if kind=='lw10' else 'actor'
    atomic_write_json(state/f'active_{pointer}.json',{'status':'committed','update':128})
    draft=tmp_path/'draft';draft.mkdir();(draft/'model.safetensors').write_bytes(b'draft')
    entered,release=threading.Event(),threading.Event()
    verified=[];published=[];generating=[False]
    def verify(cp):
        entered.set()
        assert release.wait(3),'next training did not overlap verification'
        if hash_fails:raise OSError('injected verification failure')
        result=verify_checkpoint(cp);verified.append(cp['rollout_id']+1);return result
    def make_queue(root,kind):return BackgroundCommit(root,kind,verify=verify)
    def rows(u):
        return [{'rank':r,'scheduler_num_steps':u*2048,'lrs':{'policy':[1e-6]},'rng_state_sha256':str(u),
                 'last_train_step_metrics':{'rollout_id':u-1,'grad_norm':1.,'losses':{'policy_loss':1.}}} for r in range(4)]
    class Actor:
        update=128
        def get_joint_runtime_state(self):return rows(self.update)
        def train(self,rid,data):
            if rid==129:
                assert entered.wait(3)
                assert json.loads((state/f'active_{pointer}.json').read_text())['update']==128
                assert published==[129]
                release.set()
            self.update=rid+1
        def async_train(self,rid,data):return self.train(rid,data)
        def save_model(self,rid,force_sync):
            assert not generating[0]
            for name in [f'pairs/actor_iter_{rid}',f'iter_{rid:07d}']:
                p=out/name;p.mkdir(parents=True);(p/'weights').write_text(str(rid))
        def update_weights(self):
            assert not generating[0];published.append(self.update);return [True]*4
        def export_dflash_bundle(self,source,destination):
            p=Path(destination);p.mkdir(parents=True);(p/'model.safetensors').write_bytes(b'draft')
            return {'manifest':{'model_sha256':sha256(p/'model.safetensors')},'state_sha256':'state','rank_count':4}
    actor=Actor()
    def generate(rid,version):
        generating[0]=True
        cursor=out/f'rollout/global_dataset_state_dict_{rid}.pt';cursor.parent.mkdir(exist_ok=True);cursor.write_text(str(rid))
        record=save_batch(out/'async_batches',rid,version,{'logprobs':[.1],'rid':rid},cursor,0.01)
        return {'record':record,'data':rid}
    manager=SimpleNamespace(generate_async_checkpoint=SimpleNamespace(remote=generate))
    def ray_get(value):
        if isinstance(value,dict) and 'record' in value:generating[0]=False
        return value
    ray=SimpleNamespace(get=ray_get)
    helpers=SimpleNamespace(file_sha256=sha256,atomic_write_json=atomic_write_json,
        canary=lambda *a:[{'success':True}]*4,PairTransaction=PairTransaction,
        validate_runtime_transition=lambda before,after:{'scheduler_state':{},'after_num_steps':after[0]['scheduler_num_steps'],
            'policy_lr':1e-6,'dflash_lr':1.5e-4,'rng_state_sha256_by_rank':{str(r['rank']):r['rng_state_sha256'] for r in after},'rank_rows':after})
    source={'status':'committed','update':128,'pair':{'actor':'A128','draft':'D128'},
            'checkpoint':{'actor_path':str(out/'oldactor'),'draft_path':str(draft),'fixed_draft_sha256':sha256(draft/'model.safetensors')}}
    common={'Path':Path,'time':time,'json':json,'ray':ray,'BackgroundCommit':make_queue,'sha256':sha256}
    if kind=='lw10':
        class Base:
            def __init__(self,actor,manager,urls,rid,runtime,source,pair):
                self.actor,self.manager,self.rollout_id,self.runtime,self.source_pair=actor,manager,rid,runtime,source
            def publish_draft(self,path):return [{'success':True}]*4
            def draft_canary(self):return [{'success':True}]*4
            def publish_target(self):return actor.update_weights()
            def pair_canary(self):return [{'success':True}]*4
            def rollback_pair(self,source):raise AssertionError('unexpected rollback')
            def rollback_canary(self):return [{'success':True}]*4
        base_ns={**common,'b':SimpleNamespace(UpdateHooks=Base,tree_sha256=lambda p:pytest.fail('foreground hash'),file_sha256=sha256),
                 'OUT':out,'pu':lambda rid:rid+1}
        definitions(ROOT/'tools/joint_dflash_lrx_e0s10000_long512.py',['Hooks'],base_ns)
        impl=SimpleNamespace(Hooks=base_ns['Hooks'],OUT=out,REP=report,STATE=state,STOP=tmp_path/'STOP',PIN={128},
                             retain=lambda u,protected_cursor_rollouts: {'status':'PASS','retained_updates':[u]})
        ns={**common,'impl':impl,'b':helpers,'contract':lambda:{}}
        definitions(ROOT/'tools/joint_dflash_lw10_async_s1.py',['Hooks','Operations'],ns)
        ops=ns['Operations'](actor,manager,[],source)
    else:
        import shutil,math
        frozen=ROOT.parent/'frozen/frozen_async/driver.py'
        if not frozen.exists():frozen=ROOT/'frozen_async/driver.py'
        if not frozen.exists():frozen=ROOT.parent/'slime-bgverify-20261208/frozen/frozen_async/driver.py'
        ns={**common,'shutil':shutil,'math':math,'OUT':out,'REPORT':report,'RUN':tmp_path,'DRAFT':draft,'PERMANENT':{128}}
        definitions(frozen,['validate_runtime','publish_checkpoint','retain','Operations'],ns)
        ops=ns['Operations'](actor,manager,helpers,ray,[],source,{})
    try:
        if hash_fails:
            with pytest.raises(OSError,match='injected verification failure'):run_pipeline(128,131,ops)
            assert published==[129]
            assert json.loads((state/f'active_{pointer}.json').read_text())['update']==128
            assert not (out/'iter_0000129').exists()
            return
        run_pipeline(128,131,ops)
        ops.finish()
        assert verified==[129,130,131]
        assert published==[129,130,131]
        active=json.loads((state/f'active_{pointer}.json').read_text())
        assert active['update']==131
        manifest=json.loads(Path(active['manifest']).read_text())
        assert manifest['checkpoint']['async_pipeline']['consumed']['rollout_id']==130
        assert manifest['checkpoint']['async_pipeline']['pending'] is None
        # A previous checkpoint's cleanup must not delete next-cycle cursor/batch.
        assert (out/'rollout/global_dataset_state_dict_130.pt').exists()
    finally:
        release.set()
        if hasattr(ops,'verifier'):
            if hash_fails:
                with pytest.raises(OSError):ops.verifier.close()
            else:ops.verifier.close()
