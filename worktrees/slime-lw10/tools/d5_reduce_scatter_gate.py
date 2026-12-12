from __future__ import annotations

import os
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.distributed.distributed_c10d import AllgatherOptions

from slime.utils.reloadable_process_group import monkey_patch_torch_dist


def main() -> None:
    monkey_patch_torch_dist()
    dist.init_process_group("nccl", timeout=timedelta(seconds=60))
    rank = dist.get_rank()
    torch.cuda.set_device(rank)
    group = dist.new_group(ranks=[0, 1], backend="nccl", timeout=timedelta(seconds=60))

    source = torch.tensor(
        [1.0 + rank, 2.0 + rank, 3.0 + rank, 4.0 + rank],
        device=f"cuda:{rank}",
    )
    output = torch.empty(2, device=f"cuda:{rank}")
    opts = dist.ReduceScatterOptions()
    work = group.reduce_scatter_single(output, source, opts)
    work.wait()

    expected = torch.tensor(
        [3.0, 5.0] if rank == 0 else [7.0, 9.0],
        device=f"cuda:{rank}",
    )
    torch.testing.assert_close(output, expected)

    gather_input = torch.tensor([10.0 + 2 * rank, 11.0 + 2 * rank], device=f"cuda:{rank}")
    gather_output = torch.empty(4, device=f"cuda:{rank}")
    gather_opts = AllgatherOptions()
    gather_work = group.all_gather_single(gather_output, gather_input, gather_opts)
    gather_work.wait()
    torch.testing.assert_close(
        gather_output,
        torch.tensor([10.0, 11.0, 12.0, 13.0], device=f"cuda:{rank}"),
    )
    coalesced_outputs = [
        torch.empty_like(output),
        torch.empty_like(output),
    ]
    coalesced_work = group.reduce_scatter_single_coalesced(
        coalesced_outputs,
        [source, source * 2],
        opts,
    )
    coalesced_work.wait()
    torch.testing.assert_close(coalesced_outputs[0], expected)
    torch.testing.assert_close(coalesced_outputs[1], expected * 2)

    coalesced_gather_inputs = [gather_input, gather_input + 10]
    coalesced_gather_outputs = [torch.empty_like(gather_output), torch.empty_like(gather_output)]
    coalesced_gather_work = group.all_gather_single_coalesced(
        coalesced_gather_outputs,
        coalesced_gather_inputs,
        gather_opts,
    )
    coalesced_gather_work.wait()
    for actual, base in zip(coalesced_gather_outputs, (10.0, 20.0), strict=True):
        torch.testing.assert_close(
            actual,
            torch.tensor([base, base + 1, base + 2, base + 3], device=f"cuda:{rank}"),
        )

    print(
        f"rank={rank} reduce_scatter={output.cpu().tolist()} "
        f"all_gather={gather_output.cpu().tolist()} PASS",
        flush=True,
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
