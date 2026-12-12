"""Offline recovery of bounded background verification. Never infer from latest.txt."""
import argparse
import json
import os
import re
import tempfile
import uuid
from pathlib import Path
from async_s1.state import sha256


def recover(out, state, kind, expected_update):
    out, state = Path(out), Path(state)
    pointer = json.loads((state/f'active_{kind}.json').read_text())
    path = Path(pointer['manifest'])
    manifest = json.loads(path.read_text())
    update = pointer['update']
    if (pointer['status'] != 'committed' or manifest['status'] != 'committed'
            or manifest['update'] != update or update != expected_update):
        raise ValueError('Recovery requires the requested verified committed checkpoint')
    if path.resolve() != (state/'updates'/f'u{update:06d}'/f'{kind}_manifest.json').resolve():
        raise ValueError('Recovery manifest must belong to this experiment')
    cp = manifest['checkpoint']
    for key in ('actor_path', 'megatron_path', 'draft_path', 'fixed_draft_path'):
        if key in cp and not Path(cp[key]).exists():
            raise ValueError(f'Missing committed artifact: {key}')
    for record in [cp, cp.get('async_pipeline', {}).get('pending')]:
        if record:
            for p, h in [('cursor_path','cursor_sha256'),('path','sha256')]:
                if p in record and sha256(record[p]) != record[h]:
                    raise ValueError(f'Committed cursor/batch checksum mismatch: {record[p]}')
    # A save can advance Megatron's marker before background verification passes.
    # Keep the verified pending batch rid=update; newer artifacts must not be reused.
    moves = []
    for pattern, minimum in [('iter_*', update), ('pairs/actor_iter_*', update),
                             ('pairs/D*', update+1), ('rollout/global_dataset_state_dict_*.pt', update+1),
                             ('async_batches/rollout_*.pkl', update+1)]:
        for p in out.glob(pattern):
            match = re.search(r'(\d+)(?:\.pt|\.pkl)?$', p.name)
            if match and int(match[1]) >= minimum:
                moves.append((p,Path('output')/p.relative_to(out)))
    for p in (state/'updates').glob('u*'):
        if re.fullmatch(r'u\d+',p.name) and int(p.name[1:])>update:
            moves.append((p,Path('state')/p.relative_to(state)))
    for pattern in ['UPDATE_*.json','PUBLISHED_UPDATE_*.json']:
        for p in state.parent.glob(pattern):
            match=re.search(r'(\d+)\.json$',p.name)
            if match and int(match[1])>update:
                moves.append((p,Path('report')/p.name))
    published=state/f'published_{kind}.json'
    if published.exists():moves.append((published,Path('state')/published.name))
    quarantine=out/'.unverified-quarantine'/uuid.uuid4().hex
    for source, relative in moves:
        destination=quarantine/relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        source.rename(destination)  # Preserve evidence; never recursively delete.
    fd, temporary=tempfile.mkstemp(dir=out,prefix='.latest-verified-')
    try:
        with os.fdopen(fd,'w') as f:
            f.write(str(update-1));f.flush();os.fsync(f.fileno())
        os.replace(temporary,out/'latest_checkpointed_iteration.txt')
        descriptor=os.open(out,os.O_RDONLY)
        try:os.fsync(descriptor)
        finally:os.close(descriptor)
    finally:
        if os.path.exists(temporary):os.unlink(temporary)
    return {'update':update,'quarantine':str(quarantine) if moves else None,
            'moved':[str(p) for p,_ in moves]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--state',type=Path,required=True)
    parser.add_argument('--kind',choices=['pair','actor'],required=True)
    parser.add_argument('--start',type=int,required=True)
    args=parser.parse_args()
    if '_bgverify_' not in args.out.name:
        raise SystemExit('Refusing recovery outside a background-verification experiment')
    for path in Path('/proc').glob('[0-9]*/comm'):
        try:name=path.read_text().strip()
        except (OSError,ProcessLookupError):continue
        if name=='gcs_server':raise SystemExit('Ray is running; offline recovery refused')
    print(json.dumps(recover(args.out,args.state,args.kind,args.start),indent=2))


if __name__=='__main__':main()
