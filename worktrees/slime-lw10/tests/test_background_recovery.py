import json
from pathlib import Path
import pytest
from async_s1.recovery import recover
from async_s1.state import save_batch
from slime.backends.megatron_utils.online_dflash_joint.pair_transaction import atomic_write_json


def test_recovery_keeps_verified_pending_batch_and_quarantines_newer_files(tmp_path):
    out=tmp_path/'out';state=tmp_path/'report/joint_state';out.mkdir()
    for name in ['iter_0000128','iter_0000129','pairs/actor_iter_128','pairs/actor_iter_129','pairs/D129','pairs/D130']:
        (out/name).mkdir(parents=True)
    for rid in [129,130]:
        cursor=out/f'rollout/global_dataset_state_dict_{rid}.pt';cursor.parent.mkdir(exist_ok=True);cursor.write_text(str(rid))
        record=save_batch(out/'async_batches',rid,rid-1,{'rid':rid},cursor,.1)
        if rid==129:pending=record
    manifest=state/'updates/u000129/pair_manifest.json'
    atomic_write_json(manifest,{'status':'committed','update':129,'checkpoint':{
        'actor_path':str(out/'pairs/actor_iter_128'),'megatron_path':str(out/'iter_0000128'),
        'draft_path':str(out/'pairs/D129'),'async_pipeline':{'pending':pending}}})
    atomic_write_json(state/'active_pair.json',{'status':'committed','update':129,'manifest':str(manifest)})
    atomic_write_json(state/'updates/u000130/published_manifest.json',{'status':'published_pending_verification'})
    atomic_write_json(state/'published_pair.json',{'update':130})
    atomic_write_json(state.parent/'PUBLISHED_UPDATE_130.json',{'update':130})
    (out/'latest_checkpointed_iteration.txt').write_text('129')
    result=recover(out,state,'pair',129)
    assert result['update']==129
    assert (out/'latest_checkpointed_iteration.txt').read_text()=='128'
    assert not (out/'iter_0000129').exists()
    assert not (state/'updates/u000130').exists()
    assert (out/'iter_0000128').exists() and (out/'pairs/D129').exists()
    assert Path(pending['path']).exists() and Path(pending['cursor_path']).exists()
    assert not (out/'async_batches/rollout_0000130.pkl').exists()
    assert not (out/'rollout/global_dataset_state_dict_130.pt').exists()
    assert (Path(result['quarantine'])/'output/iter_0000129').exists()
    # Idempotent recovery must not archive verified state or pending batch.
    assert recover(out,state,'pair',129)['moved']==[]


def test_recovery_rejects_pointer_mismatch_without_writes(tmp_path):
    state=tmp_path/'state';out=tmp_path/'out';out.mkdir()
    manifest=state/'updates/u000129/actor_manifest.json'
    atomic_write_json(manifest,{'status':'published_pending_verification','update':129})
    atomic_write_json(state/'active_actor.json',{'status':'committed','update':129,'manifest':str(manifest)})
    (out/'latest_checkpointed_iteration.txt').write_text('999')
    with pytest.raises(ValueError):recover(out,state,'actor',129)
    assert (out/'latest_checkpointed_iteration.txt').read_text()=='999'
