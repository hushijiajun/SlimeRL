import importlib.util
from pathlib import Path

import pytest
import torch


MODULE_PATH = Path(__file__).parents[1] / "tools" / "d5_chunk_benchmark.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("d5_chunk_benchmark", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _payload():
    return {
        "format_version": 2,
        "samples": [
            {"rollout_position": i, "tokens": torch.tensor([i]), "response_lengths": i + 1}
            for i in range(6)
        ],
        "dp_shards": [
            {
                "data_parallel_rank": 0,
                "partition": [4, 0, 2],
                "micro_batch_indices": [[2, 0], [1]],
                "num_microbatches": [2],
                "global_batch_sizes": [6],
            },
            {
                "data_parallel_rank": 1,
                "partition": [5, 1, 3],
                "micro_batch_indices": [[1], [2, 0]],
                "num_microbatches": [2],
                "global_batch_sizes": [6],
            },
        ],
    }


def test_reconstruct_first_microbatch_preserves_shard_order_and_reindexes():
    module = _load_module()

    batch = module.reconstruct_shard(_payload(), dp_rank=0, microbatch_limit=1)

    assert batch["micro_batch_indices"] == [[0, 1]]
    assert batch["rollout_position"] == [2, 4]
    assert [tensor.item() for tensor in batch["tokens"]] == [2, 4]
    assert batch["response_lengths"] == [3, 5]


def test_reconstruct_two_microbatches_keeps_first_occurrence_mapping():
    module = _load_module()

    batch = module.reconstruct_shard(_payload(), dp_rank=1, microbatch_limit=2)

    assert batch["micro_batch_indices"] == [[0], [1, 2]]
    assert batch["rollout_position"] == [1, 3, 5]


def test_reconstruct_rejects_unknown_dp_rank_and_excess_limit():
    module = _load_module()

    with pytest.raises(ValueError, match="DP rank 2"):
        module.reconstruct_shard(_payload(), dp_rank=2, microbatch_limit=1)
    with pytest.raises(ValueError, match="only 2"):
        module.reconstruct_shard(_payload(), dp_rank=0, microbatch_limit=3)


def test_config_matrix_contains_baseline_and_requested_candidates():
    module = _load_module()

    assert module.CHUNK_CONFIGS == {
        "f16_o4": (16, 4),
        "f32_o4": (32, 4),
        "f16_o8": (16, 8),
        "f32_o8": (32, 8),
    }
