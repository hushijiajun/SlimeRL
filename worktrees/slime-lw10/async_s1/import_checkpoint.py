"""Explicit, offline fork of a pinned synchronous checkpoint. Never link files."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from async_s1.config import paths
from async_s1.state import sha256

PIN = {1, 2, 3, 16, *range(32, 513, 32)}


def tree_sha256(root):
    root = Path(root)
    digest = hashlib.sha256()
    files = sorted(p for p in root.rglob('*') if p.is_file())
    if not files:
        raise ValueError('Empty checkpoint')
    for p in files:
        digest.update(str(p.relative_to(root)).encode())
        digest.update(str(p.stat().st_size).encode())
        with p.open('rb') as f:
            for block in iter(lambda: f.read(8 << 20), b''):
                digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(data,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(path)


def import_checkpoint(source_manifest, out, report, *, allow_unpinned=False):
    out, report = Path(out), Path(report)
    source_manifest = Path(source_manifest)
    original = source_manifest.read_bytes()
    manifest = json.loads(original)
    update = manifest['update']
    if manifest['status'] != 'committed' or not 0 < update < 512:
        raise ValueError('Import requires a committed synchronous step in [1, 511]')
    if update not in PIN and not allow_unpinned:
        raise ValueError('Import requires a pinned, committed synchronous step below 512')
    cp = manifest['checkpoint']
    if 'async_pipeline' in cp or cp['rollout_id'] != update-1:
        raise ValueError('This importer only forks synchronous checkpoints')
    if out.exists() or report.exists():
        raise FileExistsError('Async destination already exists; refusing overwrite')
    # All writes target a new directory. Failed verification leaves no active pointer.
    out.mkdir(parents=True)
    source_root = Path(cp['megatron_path']).parent
    mapping = {'actor_path': out/f'pairs/actor_iter_{update-1}',
               'megatron_path': out/f'iter_{update-1:07d}',
               'draft_path': out/f'pairs/D{update}',
               'cursor_path': out/f'rollout/global_dataset_state_dict_{update-1}.pt'}
    for key, target in mapping.items():
        src=Path(cp[key]);target.parent.mkdir(parents=True,exist_ok=True)
        if src.is_dir():shutil.copytree(src,target)
        else:shutil.copy2(src,target)
    checks={'actor':tree_sha256(mapping['actor_path']),
            'megatron':tree_sha256(mapping['megatron_path']),
            'draft':sha256(mapping['draft_path']/'model.safetensors'),
            'cursor':sha256(mapping['cursor_path'])}
    for key,value in checks.items():
        if value != cp[key+'_sha256']:
            raise ValueError(f'{key} hash mismatch')
    if source_manifest.read_bytes()!=original:
        raise ValueError('Source manifest changed during import')
    def relocate(value):
        if isinstance(value,str):return value.replace(str(source_root),str(out))
        if isinstance(value,list):return [relocate(v) for v in value]
        if isinstance(value,dict):return {k:relocate(v) for k,v in value.items()}
        return value
    manifest=relocate(manifest)
    mp=report/'joint_state/updates'/f'u{update:06d}'/'pair_manifest.json'
    write_json(report/'ASYNC_IMPORT.json',{'status':'PASS','source_manifest':str(source_manifest),
                                         'source_manifest_sha256':hashlib.sha256(original).hexdigest(),
                                         'allow_unpinned':allow_unpinned,
                                         'checks':checks,'warmup_staleness':0})
    (report/'original_sync_manifest.json').write_bytes(original)
    write_json(mp,manifest)
    (out/'latest_checkpointed_iteration.txt').write_text(str(update-1))
    write_json(report/'joint_state/active_pair.json',{'schema_version':1,'status':'committed','update':update,'manifest':str(mp)})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-manifest',type=Path,required=True)
    parser.add_argument('--allow-unpinned',action='store_true',
                        help='Import an unpinned committed checkpoint only after its source training has stopped')
    opts=parser.parse_args();p=paths()
    import_checkpoint(opts.source_manifest,p['out'],p['report'],allow_unpinned=opts.allow_unpinned)
    print('Import verified; no training launched.')
