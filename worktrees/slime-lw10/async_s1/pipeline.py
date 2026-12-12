"""One lookahead batch; never publish weights while generation is in flight."""


def validate_batch(batch, rollout_id, *, warmup=False):
    record = batch['record']
    lag = rollout_id - record['behavior_update']
    allowed = (0, 1) if warmup else (1,)
    if record['rollout_id'] != rollout_id or lag not in allowed:
        raise ValueError(f'Invalid staleness/rollout: training={rollout_id}, batch={record}')
    return lag


def run_pipeline(start, end, ops, current=None):
    if start >= end:
        return
    warmup = current is None
    if warmup:
        current = ops.resolve(ops.generate(start, start))
    for rid in range(start, end):
        validate_batch(current, rid, warmup=warmup and rid == start)
        if ops.should_stop():
            return
        # Submit first: the next batch uses the still-published pair A_rid/D_rid.
        future = ops.generate(rid + 1, rid) if rid + 1 < end else None
        runtime = ops.train(rid, current)
        # Both sides must succeed before checkpoint publication may begin.
        following = ops.resolve(future) if future is not None else None
        if following is not None:
            validate_batch(following, rid + 1)
        ops.commit(rid, current, following, runtime)
        current = following
