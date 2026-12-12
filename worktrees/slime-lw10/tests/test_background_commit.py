import copy
import json
import threading
from pathlib import Path

import pytest

from async_s1.background_commit import BackgroundCommit, verify_checkpoint
from async_s1.pipeline import run_pipeline
from slime.backends.megatron_utils.online_dflash_joint.pair_transaction import atomic_write_json, PairTransaction
from test_online_dflash_joint_pair_transaction import FakeHooks


def candidate(tmp, update=129):
    out = tmp / 'out'
    for name in [f'pairs/actor_iter_{update-1}', f'iter_{update-1:07d}']:
        path = out/name
        path.mkdir(parents=True, exist_ok=True)
        (path/'weights').write_bytes(b'checkpoint bytes')
    return {'status': 'published_pending_verification', 'update': update,
            'checkpoint': {'actor_path': str(out/f'pairs/actor_iter_{update-1}'),
                           'megatron_path': str(out/f'iter_{update-1:07d}')}}


def test_next_cycle_overlaps_verification_and_commits_in_order(tmp_path):
    entered, next_compute = threading.Event(), threading.Event()
    verified = []
    def verify(cp):
        entered.set()
        assert next_compute.wait(3), 'verification blocked next generation/training'
        return {'actor_sha256': 'a'*64, 'megatron_sha256': 'b'*64}
    queue = BackgroundCommit(tmp_path/'state', 'pair', verify=verify)
    class Ops:
        source = 128
        def generate(self, rid, version):
            assert version == self.source
            if rid == 130:
                assert entered.wait(3)
                assert not (tmp_path/'state/active_pair.json').exists()
                assert json.loads((tmp_path/'state/published_pair.json').read_text())['update'] == 129
            return {'record': {'rollout_id': rid, 'behavior_update': version}}
        def resolve(self, batch): return batch
        def train(self, rid, batch):
            if rid == 129: next_compute.set()
        def should_stop(self): queue.check(); return False
        def commit(self, rid, batch, pending, trained):
            previous = queue.drain()
            if previous: verified.append(previous['update'])
            self.source = rid+1
            queue.submit(candidate(tmp_path, rid+1), {'status': 'PASS'})
    try:
        run_pipeline(128, 131, Ops())
        verified.append(queue.drain()['update'])
        assert verified == [129, 130, 131]
        assert json.loads((tmp_path/'state/active_pair.json').read_text())['update'] == 131
    finally:
        next_compute.set(); queue.close()


def test_failure_leaves_durable_pointer_and_refuses_more_work(tmp_path):
    root = tmp_path/'state'
    atomic_write_json(root/'active_actor.json', {'status': 'committed', 'update': 128})
    def fail(cp): raise OSError('bad checkpoint')
    q = BackgroundCommit(root, 'actor', verify=fail)
    q.submit(candidate(tmp_path), {})
    try:
        with pytest.raises(OSError, match='bad checkpoint'): q.drain()
        with pytest.raises(OSError, match='bad checkpoint'): q.check()
        with pytest.raises(OSError, match='bad checkpoint'): q.submit(candidate(tmp_path,130), {})
        assert json.loads((root/'active_actor.json').read_text())['update'] == 128
        assert not (root/'updates/u000129/actor_manifest.json').exists()
        assert json.loads((root/'updates/u000129/verification.json').read_text())['status'] == 'failed'
    finally:
        with pytest.raises(OSError): q.close()


def test_only_one_inflight_and_snapshot_not_shared(tmp_path):
    release = threading.Event()
    def verify(cp):
        assert release.wait(3)
        assert cp['actor_path'].endswith('actor_iter_128')
        return {'actor_sha256': 'a'*64, 'megatron_sha256': 'b'*64}
    q=BackgroundCommit(tmp_path/'state','pair',verify=verify)
    m=candidate(tmp_path);q.submit(m,{})
    try:
        m['checkpoint']['actor_path']='mutated'
        with pytest.raises(RuntimeError,match='drain'):q.submit(candidate(tmp_path,130),{})
    finally:
        release.set();q.close()
    assert json.loads((tmp_path/'state/active_pair.json').read_text())['update']==129


def test_real_hash_matches_existing_tree_format_and_checks_pending(tmp_path):
    import hashlib
    m=candidate(tmp_path);cp=m['checkpoint']
    expected=hashlib.sha256(b'weights'+str(len(b'checkpoint bytes')).encode()+b'checkpoint bytes').hexdigest()
    assert verify_checkpoint(cp)['actor_sha256']==expected
    cursor=tmp_path/'cursor';cursor.write_bytes(b'cursor')
    cp['async_pipeline']={'consumed':{'cursor_path':str(cursor),'cursor_sha256':'wrong'},'pending':None}
    with pytest.raises(ValueError,match='checksum'):verify_checkpoint(cp)


def test_deferred_pair_publication_does_not_claim_committed(tmp_path):
    hooks=FakeHooks()
    tx=PairTransaction(state_root=tmp_path,update=1,source_pair={'actor':'A0','draft':'D0'},
                       next_pair={'actor':'A1','draft':'D1'},frozen_contract={},hooks=hooks,defer_commit=True)
    manifest=tx.execute()
    assert manifest['status']=='published_pending_verification'
    assert (tmp_path/'published_pair.json').exists()
    assert not (tmp_path/'active_pair.json').exists()
    assert not (tmp_path/'updates/u000001/pair_manifest.json').exists()


@pytest.mark.parametrize('failure',['draft_ack','target_ack','pair_canary'])
def test_deferred_pair_publish_failure_rolls_back_without_pointer(tmp_path,failure):
    hooks=FakeHooks(failure)
    tx=PairTransaction(state_root=tmp_path,update=1,source_pair={'actor':'A0','draft':'D0'},
                       next_pair={'actor':'A1','draft':'D1'},frozen_contract={},hooks=hooks,defer_commit=True)
    with pytest.raises(RuntimeError):tx.execute()
    assert hooks.actor=='A0' and hooks.draft=='D0'
    assert not (tmp_path/'published_pair.json').exists()
    assert not (tmp_path/'active_pair.json').exists()
