import json
from pathlib import Path
import pytest
from async_s1.import_checkpoint import import_checkpoint, tree_sha256
from async_s1.state import sha256


def source(tmp_path, update=96):
    out=tmp_path/'sync';out.mkdir()
    paths={'actor_path':out/'pairs/actor_iter_95','megatron_path':out/'iter_0000095','draft_path':out/'pairs/D96'}
    for name,p in paths.items():
        p.mkdir(parents=True);(p/('model.safetensors' if name=='draft_path' else 'weights')).write_bytes(name.encode())
    cursor=out/'rollout/global_dataset_state_dict_95.pt';cursor.parent.mkdir();cursor.write_bytes(b'cursor')
    cp={k:str(v) for k,v in paths.items()};cp.update(actor_sha256=tree_sha256(paths['actor_path']),megatron_sha256=tree_sha256(paths['megatron_path']),draft_sha256=sha256(paths['draft_path']/'model.safetensors'),cursor_path=str(cursor),cursor_sha256=sha256(cursor),rollout_id=95)
    p=tmp_path/'manifest.json';p.write_text(json.dumps({'status':'committed','update':96,'pair':{'actor':'A96','draft':'D96'},'checkpoint':cp}))
    if update != 96:
        data=json.loads(p.read_text())
        for key in ('actor_path', 'megatron_path', 'draft_path', 'cursor_path'):
            old=Path(data['checkpoint'][key])
            name=old.name.replace('0000095',f'{update-1:07d}').replace('_95',f'_{update-1}').replace('D96',f'D{update}')
            new=old.with_name(name);old.rename(new);data['checkpoint'][key]=str(new)
        data.update(update=update,pair={'actor':f'A{update}','draft':f'D{update}'})
        data['checkpoint']['rollout_id']=update-1
        p.write_text(json.dumps(data))
    return p


def test_unpinned_import_requires_explicit_stopped_source_override(tmp_path):
    p=source(tmp_path,133);out=tmp_path/'async';report=tmp_path/'report'
    with pytest.raises(ValueError,match='pinned'):
        import_checkpoint(p,out,report)
    import_checkpoint(p,out,report,allow_unpinned=True)
    active=json.loads((report/'joint_state/active_pair.json').read_text())
    assert active['update']==133
    manifest=json.loads(Path(active['manifest']).read_text())
    assert Path(manifest['checkpoint']['megatron_path'])==out/'iter_0000132'
    assert Path(manifest['checkpoint']['draft_path'])==out/'pairs/D133'


def test_import_copies_verifies_and_does_not_modify_source(tmp_path):
    p=source(tmp_path);old=p.read_bytes();out=tmp_path/'async';report=tmp_path/'report'
    import_checkpoint(p,out,report)
    assert p.read_bytes()==old
    assert (out/'latest_checkpointed_iteration.txt').read_text()=='95'
    active=json.loads((report/'joint_state/active_pair.json').read_text())
    manifest=json.loads(Path(active['manifest']).read_text())
    assert active['update']==96
    assert Path(manifest['checkpoint']['actor_path']).is_relative_to(out)
    assert (report/'ASYNC_IMPORT.json').exists()
    with pytest.raises(FileExistsError):
        import_checkpoint(p,out,report)


def test_import_does_not_publish_corrupt_checkpoint(tmp_path):
    p=source(tmp_path);m=json.loads(p.read_text());Path(m['checkpoint']['actor_path'],'weights').write_bytes(b'bad')
    with pytest.raises(ValueError,match='hash'):
        import_checkpoint(p,tmp_path/'async',tmp_path/'report')
    assert not (tmp_path/'report/joint_state/active_pair.json').exists()
