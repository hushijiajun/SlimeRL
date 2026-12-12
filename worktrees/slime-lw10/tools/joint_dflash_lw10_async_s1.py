#!/usr/bin/env python3
"""LW10 with one-step-stale, durable rollout prefetch on separate GPUs."""
import json
import time
from pathlib import Path

import ray
import joint_dflash_lrx_e0s10000_lw10_long512 as sync
from async_s1.config import paths, selected_objective_chunk_blocks, INITIAL_ACTOR, INITIAL_DRAFT
from async_s1.pipeline import run_pipeline
from async_s1.background_commit import BackgroundCommit
from async_s1.state import sha256
from slime.observability.logging_utils import configure_logger, finish_tracking, init_tracking
from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args

impl = sync.impl
b = impl.b
P = paths()
impl.CASE = P['case']
impl.A0, impl.D0 = INITIAL_ACTOR, INITIAL_DRAFT
b.D5_D1 = INITIAL_DRAFT
impl.OUT, impl.REP = P['out'], P['report']
impl.STATE = P['report']/'joint_state'
impl.STOP = P['run']/'STOP_REQUESTED'
b.OUTPUT_ROOT, b.REPORT_ROOT, b.STATE_ROOT = impl.OUT, impl.REP, impl.STATE
base_contract = sync.contract


def contract():
    result = base_contract()
    result['chunks']['objective'] = selected_objective_chunk_blocks()
    result['execution'] = {'mode': 'async_s1', 'max_staleness': 1,
                           'prefetch_batches': 1, 'warmup_staleness': 0,
                           'durable_pending_batch': True,
                           'checkpoint_verification': 'background_bounded_1'}
    return result


impl.contract = b.frozen_contract = contract


class Hooks(impl.Hooks):
    def __init__(self, *args, consumed, pending, **kwargs):
        super().__init__(*args, **kwargs)
        self.consumed, self.pending = consumed, pending

    def save_cursor(self):
        # The manager may already have generated rid+1. Never save its live cursor
        # under rid: generate_async_checkpoint captured the exact cursor earlier.
        record = self.consumed['record']
        expected = impl.OUT/f'rollout/global_dataset_state_dict_{self.rollout_id}.pt'
        if Path(record['cursor_path']) != expected or sha256(expected) != record['cursor_sha256']:
            raise RuntimeError('Consumed batch cursor does not match checkpoint')

    def stage_joint_checkpoint(self):
        result = super().stage_joint_checkpoint(hash_trees=False)
        result['async_pipeline'] = {
            'schema_version': 1, 'max_staleness': 1,
            'consumed': self.consumed['record'],
            'pending': self.pending['record'] if self.pending is not None else None,
        }
        return result


class Operations:
    def __init__(self, actor, manager, urls, source):
        self.actor, self.manager, self.urls, self.source = actor, manager, urls, source
        self.verifier = BackgroundCommit(impl.STATE, "pair")

    def generate(self, rid, version):
        self.verifier.check()
        if self.source['pair'] != {'actor': f'A{version}', 'draft': f'D{version}'}:
            raise RuntimeError('Generation source does not match published pair')
        return self.manager.generate_async_checkpoint.remote(rid, version)

    def resolve(self, future):
        return ray.get(future)

    def should_stop(self):
        self.verifier.check()
        return impl.STOP.exists()

    def train(self, rid, batch):
        self.verifier.check()
        before = self.actor.get_joint_runtime_state()
        started = time.perf_counter()
        ray.get(self.actor.async_train(rid, batch['data']))
        runtime = b.validate_runtime_transition(before, self.actor.get_joint_runtime_state())
        return {'runtime': runtime, 'joint_train_s': time.perf_counter()-started}

    def finish(self, protected_batches=()):
        # Called before staging the next checkpoint, and on orderly exit.
        # Retention is driver-only: the verifier never deletes anything.
        manifest = self.verifier.drain()
        if manifest is None:
            return
        update = manifest['update']
        keep_updates = impl.PIN | {update, update-1}
        keep_batches = keep_updates | {u-1 for u in keep_updates} | set(protected_batches)
        retention = impl.retain(update, protected_cursor_rollouts=keep_batches)
        for path in (impl.OUT/'async_batches').glob('rollout_*.pkl'):
            rid = int(path.stem.split('_')[1])
            if rid < update and rid not in keep_batches:
                path.unlink()
        b.atomic_write_json(impl.STATE/'updates'/f'u{update:06d}'/'retention.json', retention)
        if self.source.get('update') == update:
            self.source = manifest

    def commit(self, rid, batch, pending, trained):
        started = time.perf_counter()
        self.finish(protected_batches=(rid, rid+1))
        backpressure_s = time.perf_counter()-started
        source = {**self.source['pair'],
                  'actor_path': self.source['checkpoint']['actor_path'],
                  'draft_path': self.source['checkpoint']['draft_path']}
        next_pair = {'actor': f'A{rid+1}', 'draft': f'D{rid+1}'}
        hooks = Hooks(self.actor, self.manager, self.urls, rid, trained['runtime'], source,
                      next_pair, consumed=batch, pending=pending)
        transaction = b.PairTransaction(state_root=impl.STATE, update=rid+1, source_pair=source,
                                       next_pair=next_pair, frozen_contract=contract(), hooks=hooks,
                                       defer_commit=True)
        started = time.perf_counter()
        manifest = transaction.execute()
        publish_s = time.perf_counter()-started
        self.source = manifest  # Online version; durable active_pair stays behind until verified.
        record = {
            'status': 'published_pending_verification', 'rollout_id': rid, 'pair_update': rid+1,
            'source_pair': source, 'pair': next_pair,
            'behavior_pair': {'actor': f"A{batch['record']['behavior_update']}",
                              'draft': f"D{batch['record']['behavior_update']}"},
            'staleness': rid-batch['record']['behavior_update'],
            'rollout_s': batch['record']['generation_s'], **trained,
            'foreground_checkpoint_publish_s': publish_s,
            'verification_backpressure_and_retention_s': backpressure_s,
            'pending_rollout': pending['record'] if pending is not None else None,
        }
        b.atomic_write_json(impl.REP/f'PUBLISHED_UPDATE_{rid+1:03d}.json', record)
        self.verifier.submit(manifest, record)


def run(args):
    if (args.online_dflash_objective_chunk_blocks, args.online_dflash_forward_chunk_blocks, args.online_dflash_num_anchors, args.online_dflash_loss_weight) != (selected_objective_chunk_blocks(), 32, 64, 10.0):
        raise ValueError('Chunk comparison must preserve forward=32, anchors=64 and LW10')
    if args.colocate or args.use_critic or args.offload_rollout or args.release_train:
        raise ValueError('This experiment requires the original dedicated 4+4 GPU topology')
    if args.num_rollout != 512 or args.update_weights_interval != 1:
        raise ValueError('512 updates and publication after every update are required')
    expected_load = impl.A0 if not args.start_rollout_id else impl.OUT
    if Path(args.save) != impl.OUT or Path(args.load) != expected_load:
        raise ValueError('Load/save paths must belong to the async experiment')
    if not args.start_rollout_id and impl.OUT.exists():
        raise RuntimeError('Fresh run refuses existing output directory')
    configure_logger()
    groups = create_placement_groups(args)
    init_tracking(args)
    manager = None
    ops = None
    try:
        manager, _ = create_rollout_manager(args, groups['rollout'])
        actor, critic = create_training_models(args, groups, manager)
        actor.update_weights()
        urls = ray.get(manager.get_updatable_engine_urls.remote())
        if len(urls) != 4 or critic is not None:
            raise RuntimeError('Expected four rollout engines and no critic')
        current = None
        if args.start_rollout_id:
            source, start = impl.resume(args, actor, manager, urls)
            pipeline = source['checkpoint'].get('async_pipeline')
            if source.get('training_contract', {}).get('execution', {}).get('mode') == 'async_s1':
                if not pipeline or not pipeline.get('pending'):
                    raise RuntimeError('Async recovery requires the committed pending batch')
                current = ray.get(manager.load_async_checkpoint.remote(pipeline['pending']))
            elif not (impl.REP/'ASYNC_IMPORT.json').exists():
                raise RuntimeError('Synchronous fork requires the isolated import procedure')
        else:
            start = 0
            impl.OUT.mkdir(parents=True)
            source = {'pair': {'actor': 'A0', 'draft': 'D0'},
                      'checkpoint': {'actor_path': str(impl.A0), 'draft_path': str(impl.D0)}}
            b.atomic_write_json(impl.REP/'FRESH_GATE.json', {'status': 'PASS', 'pair': source['pair'],
                                                           'canary': b.canary(urls, 'async-warmup-A0-D0')})
        ops = Operations(actor, manager, urls, source)
        run_pipeline(start, 512, ops, current=current)
        ops.finish()
        if ops.source.get('update') == 512:
            b.atomic_write_json(impl.REP/'FINAL_GATE.json', {'status': 'PASS', 'updates': 512,
                                                           'final_pair': ops.source['pair']})
        else:
            b.atomic_write_json(impl.REP/'STOPPED_SAFE.json', {'status': 'SAFE_STOP',
                                                             'active_update': ops.source.get('update', 0)})
    finally:
        try:
            if ops is not None:
                ops.verifier.close()
        finally:
            if manager is not None:
                ray.get(manager.dispose.remote())
            finish_tracking(args)


if __name__ == '__main__':
    run(parse_args())
