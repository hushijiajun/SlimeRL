"""Durable local pending batches. Load only this trusted experiment's records."""
import hashlib
import os
import pickle
import tempfile
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def save_batch(directory, rollout_id, behavior_update, payload, cursor, elapsed):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'rollout_{rollout_id:07d}.pkl'
    fd, tmp = tempfile.mkstemp(dir=directory, suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as f:
            pickle.dump(payload, f, protocol=5)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        dfd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return {'rollout_id': rollout_id, 'behavior_update': behavior_update,
            'path': str(path.resolve()), 'sha256': sha256(path),
            'cursor_path': str(Path(cursor).resolve()), 'cursor_sha256': sha256(cursor),
            'generation_s': elapsed}


def load_batch(record):
    if sha256(record['path']) != record['sha256']:
        raise ValueError('Pending batch checksum mismatch')
    if sha256(record['cursor_path']) != record['cursor_sha256']:
        raise ValueError('Pending cursor checksum mismatch')
    with Path(record['path']).open('rb') as f:
        return pickle.load(f)
