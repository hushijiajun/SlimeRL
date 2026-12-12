import copy
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from async_s1.pipeline import run_pipeline, validate_batch
from async_s1.state import save_batch, load_batch


class Pipeline:
    def __init__(self, fail=None):
        self.pool = ThreadPoolExecutor(1)
        self.training = threading.Event()
        self.generated = threading.Event()
        self.fail = fail
        self.generating = False
        self.pair = 96
        self.committed = []
        self.behaviors = []

    def generate(self, rid, version):
        assert version == self.pair
        self.behaviors.append((rid, version))
        def work():
            self.generating = True
            try:
                if rid == 97:
                    assert self.training.wait(2), 'generation and training did not overlap'
                    if self.fail == 'generate':
                        raise RuntimeError('generation failed')
                return {'record': {'rollout_id': rid, 'behavior_update': version}, 'data': rid}
            finally:
                self.generating = False
                if rid == 97:
                    self.generated.set()
        return self.pool.submit(work)

    def resolve(self, future):
        return future.result(timeout=3)

    def train(self, rid, batch):
        assert batch['data'] == rid
        if rid == 96:
            self.training.set()
            assert self.generated.wait(2)
        if self.fail == 'train':
            raise RuntimeError('training failed')
        return {'update_successful': True}

    def commit(self, rid, batch, pending, runtime):
        assert not self.generating, 'weights published during generation'
        if self.fail == 'publish':
            raise RuntimeError('publication failed')
        self.committed.append((rid + 1, copy.deepcopy(batch['record']), copy.deepcopy(pending)))
        self.pair = rid + 1

    def should_stop(self):
        return False


@pytest.mark.parametrize('failure', [None, 'generate', 'train', 'publish'])
def test_overlap_bounded_staleness_and_no_commit_on_failure(failure):
    ops = Pipeline(failure)
    try:
        if failure:
            with pytest.raises(RuntimeError, match='failed'):
                run_pipeline(96, 99, ops)
            assert ops.committed == []
        else:
            run_pipeline(96, 99, ops)
            assert ops.behaviors == [(96, 96), (97, 96), (98, 97)]
            assert [x[0] for x in ops.committed] == [97, 98, 99]
            assert [x[1]['behavior_update'] for x in ops.committed] == [96, 96, 97]
            assert ops.committed[0][2]['record']['rollout_id'] == 97
            assert ops.committed[-1][2] is None  # no unused final rollout
    finally:
        ops.pool.shutdown(wait=True)


def test_resume_consumes_persisted_batch_without_regeneration():
    ops = Pipeline()
    ops.pair = 97
    try:
        run_pipeline(97, 99, ops, current={'record': {'rollout_id': 97, 'behavior_update': 96}, 'data': 97})
        assert ops.behaviors == [(98, 97)]
        assert [x[1]['rollout_id'] for x in ops.committed] == [97, 98]
    finally:
        ops.pool.shutdown(wait=True)


@pytest.mark.parametrize('rid,version', [(95, 95), (96, 94), (96, 97)])
def test_rejects_wrong_rollout_or_excess_staleness(rid, version):
    with pytest.raises(ValueError):
        validate_batch({'record': {'rollout_id': rid, 'behavior_update': version}}, 96)


def test_persisted_data_preserves_behavior_logprobs_cursor_and_buffer(tmp_path):
    cursor = tmp_path / 'cursor.pt'
    cursor.write_bytes(b'cursor after batch 97')
    payload = {'shards': [{'tokens': [[4, 5]], 'rollout_log_probs': [[-.2, -.7]], 'sample_indices': [123]}], 'buffer': ['unconsumed group']}
    record = save_batch(tmp_path/'queue', 97, 96, payload, cursor, 4.5)
    restored = load_batch(record)
    assert restored == payload
    assert record['behavior_update'] == 96
    assert record['rollout_id'] == 97
    cursor.write_bytes(b'wrong cursor')
    with pytest.raises(ValueError, match='cursor'):
        load_batch(record)


def test_corrupted_pending_data_is_rejected(tmp_path):
    cursor=tmp_path/'cursor.pt';cursor.write_bytes(b'cursor')
    record=save_batch(tmp_path/'queue',97,96,{'shards':[{'tokens':[1]}],'buffer':[]},cursor,1)
    from pathlib import Path
    Path(record['path']).write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='batch'):
        load_batch(record)
