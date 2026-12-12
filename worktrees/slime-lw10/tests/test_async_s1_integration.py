"""CPU-only integration of the real Ray manager methods and joint save hooks."""
import json
from pathlib import Path
from types import SimpleNamespace

import ray
import torch
import joint_dflash_lw10_async_s1 as driver
from slime.ray.rollout import RolloutManager
from slime.utils.misc import Box
from async_s1.state import sha256


def test_manager_captures_each_cursor_and_restores_pending_data(tmp_path, monkeypatch):
    monkeypatch.setattr(ray, 'get', lambda value: value)
    monkeypatch.setattr(ray, 'put', lambda value: value)
    cls = RolloutManager.__ray_metadata__.modified_class
    manager = object.__new__(cls)
    manager.args = SimpleNamespace(save=str(tmp_path), load=str(tmp_path))
    class Source:
        position = 0
        buffer = []
        def save(self, rid):
            path=tmp_path/f'rollout/global_dataset_state_dict_{rid}.pt'
            path.parent.mkdir(exist_ok=True)
            torch.save({'position':self.position},path)
        def load(self, rid):
            self.position=torch.load(tmp_path/f'rollout/global_dataset_state_dict_{rid}.pt')['position']
    manager.data_source=Source()
    def generate(rid):
        manager.data_source.position=rid+1
        manager.data_source.buffer=[f'buffer-after-{rid}']
        return [Box({'tokens':[torch.tensor([rid,7])], 'rollout_log_probs':[torch.tensor([-.3])], 'sample_indices':[rid]})]
    manager.generate=generate
    batch96=manager.generate_async_checkpoint(96,96)
    batch97=manager.generate_async_checkpoint(97,96)
    assert torch.load(batch96['record']['cursor_path'])['position']==97
    assert torch.load(batch97['record']['cursor_path'])['position']==98
    manager.data_source.position=1000
    manager.data_source.buffer=[]
    restored=manager.load_async_checkpoint(batch97['record'])
    assert manager.data_source.position==98
    assert manager.data_source.buffer==['buffer-after-97']
    assert torch.equal(restored['data'][0].inner['tokens'][0],torch.tensor([97,7]))
    assert torch.equal(restored['data'][0].inner['rollout_log_probs'][0],torch.tensor([-.3]))


def test_checkpoint_uses_consumed_cursor_not_prefetched_cursor(tmp_path, monkeypatch):
    monkeypatch.setattr(driver.impl,'OUT',tmp_path)
    cursor=tmp_path/'rollout/global_dataset_state_dict_96.pt'
    cursor.parent.mkdir();cursor.write_bytes(b'after96')
    pending_cursor=cursor.with_name('global_dataset_state_dict_97.pt');pending_cursor.write_bytes(b'after97')
    class Actor:
        def save_model(self,rid,force_sync):
            for p in [tmp_path/f'pairs/actor_iter_{rid}',tmp_path/f'iter_{rid:07d}']:
                p.mkdir(parents=True);(p/'weights').write_bytes(b'weights')
        def export_dflash_bundle(self,source,destination):
            p=Path(destination);p.mkdir();(p/'model.safetensors').write_bytes(b'draft')
            return {'manifest':{'model_sha256':sha256(p/'model.safetensors')},'state_sha256':'draftstate','rank_count':4}
    class Manager:
        @property
        def save(self):
            raise AssertionError('Must not overwrite consumed cursor with current live cursor')
    runtime={'scheduler_state':{},'after_num_steps':198656,'policy_lr':1e-6,'dflash_lr':1.5e-4,'rng_state_sha256_by_rank':{},'rank_rows':[]}
    consumed={'record':{'rollout_id':96,'behavior_update':96,'cursor_path':str(cursor),'cursor_sha256':sha256(cursor)}}
    pending={'record':{'rollout_id':97,'behavior_update':96,'cursor_path':str(pending_cursor),'cursor_sha256':sha256(pending_cursor)}}
    hooks=driver.Hooks(Actor(),Manager(),[],96,runtime,{'draft_path':'D96'},{'actor':'A97','draft':'D97'},consumed=consumed,pending=pending)
    cp=hooks.stage_joint_checkpoint()
    assert cp['cursor_sha256']==sha256(cursor)
    assert cp['async_pipeline']['pending']==pending['record']
    assert cp['scheduler_num_steps']==198656


def test_retention_keeps_pinned_checkpoints_pending_cursor(tmp_path,monkeypatch):
    out=tmp_path/'out';state=tmp_path/'state'
    monkeypatch.setattr(driver.impl,'OUT',out)
    monkeypatch.setattr(driver.impl,'STATE',state)
    cp={}
    for key,rel in [('actor_path','pairs/actor_iter_128'),('megatron_path','iter_0000128'),('draft_path','pairs/D129')]:
        p=out/rel;p.mkdir(parents=True);(p/'weights').write_bytes(b'weights');cp[key]=str(p)
    cursor=out/'rollout/global_dataset_state_dict_128.pt';cursor.parent.mkdir();cursor.write_bytes(b'after128');cp['cursor_path']=str(cursor)
    manifest=state/'updates/u000129/pair_manifest.json';manifest.parent.mkdir(parents=True);manifest.write_text(json.dumps({'status':'committed','checkpoint':cp}))
    result=driver.impl.retain(131,protected_cursor_rollouts={128,129,130,131})
    assert result['status']=='PASS'
    assert cursor.exists()  # Needed to resume A128's already-generated batch 128.
    assert not Path(cp['actor_path']).exists()
