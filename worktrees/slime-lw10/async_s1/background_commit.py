"""Verify immutable checkpoint files off the driver thread; commit in order.

Only this worker reads checkpoint files. It never calls Ray, publishes weights,
mutates model state, or deletes artifacts. The driver drains before staging the
next checkpoint, bounding the outstanding verification to one update.
"""
import copy
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from slime.backends.megatron_utils.online_dflash_joint.pair_transaction import atomic_write_json
from async_s1.state import sha256


def tree_sha256(path):
    """Keep the existing checkpoint digest format, including relative filenames."""
    root = Path(path)
    files = sorted(p for p in root.rglob('*') if p.is_file())
    if not files:
        raise ValueError(f'Empty checkpoint: {root}')
    digest = hashlib.sha256()
    for item in files:
        before = item.stat()
        digest.update(str(item.relative_to(root)).encode())
        digest.update(str(before.st_size).encode())
        with item.open('rb') as handle:
            for block in iter(lambda: handle.read(8 << 20), b''):
                digest.update(block)
        after = item.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError(f'Checkpoint changed during verification: {item}')
    if files != sorted(p for p in root.rglob('*') if p.is_file()):
        raise ValueError(f'Checkpoint file list changed during verification: {root}')
    return digest.hexdigest()


def verify_checkpoint(cp):
    hashes = {f'{kind}_sha256': tree_sha256(cp[f'{kind}_path']) for kind in ('actor', 'megatron')}
    for key, value in hashes.items():
        if cp.get(key) is not None and cp[key] != value:
            raise ValueError(f'Checkpoint checksum mismatch: {key}')
    records = [cp]
    pipeline = cp.get('async_pipeline', {})
    records.extend(pipeline.get(name) for name in ('consumed', 'pending'))
    for record in records:
        if not record:
            continue
        for path_key, hash_key in [('cursor_path', 'cursor_sha256'), ('path', 'sha256')]:
            if path_key in record and sha256(record[path_key]) != record[hash_key]:
                raise ValueError(f'Checkpoint checksum mismatch: {record[path_key]}')
    for path_key, hash_key in [('draft_path', 'draft_sha256'), ('fixed_draft_path', 'fixed_draft_sha256')]:
        if path_key in cp and sha256(Path(cp[path_key])/'model.safetensors') != cp[hash_key]:
            raise ValueError(f'Draft checksum mismatch: {cp[path_key]}')
    return hashes


class BackgroundCommit:
    def __init__(self, state_root, kind, *, verify=verify_checkpoint):
        if kind not in ('pair', 'actor'):
            raise ValueError(kind)
        self.root, self.kind, self.verify = Path(state_root), kind, verify
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='checkpoint-verify')
        self.future = None
        self.closed = False
        pointer = self.root/f'active_{kind}.json'
        self.last_submitted = json.loads(pointer.read_text())['update'] if pointer.exists() else None

    def check(self):
        if self.future is not None and self.future.done():
            self.future.result()  # Propagate failures; drain still owns result/retention.

    def submit(self, manifest, update_record):
        self.check()
        if self.closed:
            raise RuntimeError('Verifier is closed')
        if self.future is not None:
            raise RuntimeError('Must drain previous verification before submitting another')
        candidate = copy.deepcopy(manifest)
        update = candidate['update']
        if self.last_submitted is not None and update != self.last_submitted + 1:
            raise ValueError('Checkpoint commits must be consecutive')
        if candidate['status'] != 'published_pending_verification':
            raise ValueError('Only fully published candidates may be verified')
        directory = self.root/'updates'/f'u{update:06d}'
        atomic_write_json(directory/'published_manifest.json', candidate)
        atomic_write_json(self.root/f'published_{self.kind}.json', {
            'status': candidate['status'], 'update': update,
            'manifest': str(directory/'published_manifest.json')})
        self.future = self.pool.submit(self._commit, candidate, copy.deepcopy(update_record), time.perf_counter())
        self.last_submitted = update

    def _commit(self, manifest, record, submitted):
        directory = self.root/'updates'/f"u{manifest['update']:06d}"
        started = time.perf_counter()
        try:
            hashes = self.verify(manifest['checkpoint'])
            if not all(isinstance(hashes.get(f'{k}_sha256'), str) and len(hashes[f'{k}_sha256']) == 64 for k in ('actor','megatron')):
                raise ValueError('Verification did not return both checkpoint hashes')
            manifest['checkpoint'].update(hashes)
            manifest['status'] = 'committed'
            timing = {'status': 'verified', 'update': manifest['update'],
                      'background_verify_s': time.perf_counter()-started,
                      'submitted_to_verified_s': time.perf_counter()-submitted}
            manifest['background_verification'] = timing
            path = directory/f'{self.kind}_manifest.json'
            atomic_write_json(directory/'verification.json', timing)
            atomic_write_json(path, manifest)
            atomic_write_json(self.root.parent/f"UPDATE_{manifest['update']:03d}.json", {
                **record, 'status': 'PASS', 'manifest': str(path), **{
                    k:v for k,v in timing.items() if k not in ('status','update')},
                'timing_note': 'verification overlaps the next cycle; do not sum generation, train, and verification'})
            # This is the only recovery pointer. Never advance it before all checks pass.
            atomic_write_json(self.root/f'active_{self.kind}.json', {
                'schema_version': 1, 'status': 'committed', 'update': manifest['update'], 'manifest': str(path)})
            return manifest
        except BaseException as error:
            atomic_write_json(directory/'verification.json', {
                'status': 'failed', 'update': manifest['update'], 'error': repr(error)})
            raise

    def drain(self):
        if self.future is None:
            return None
        result = self.future.result()
        self.future = None
        return result

    def close(self):
        try:
            return self.drain()
        finally:
            self.closed = True
            self.pool.shutdown(wait=True)
