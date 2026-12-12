from types import SimpleNamespace
from unittest.mock import patch

import torch

from slime.backends.megatron_utils.update_weight.hf_weight_iterator_direct import HfWeightIteratorDirect


def test_hf_export_omits_joint_dflash_auxiliary_parameters():
    iterator = object.__new__(HfWeightIteratorDirect)
    iterator.args = SimpleNamespace()
    iterator.model_name = "qwen2"
    iterator.quantization_config = None
    iterator.transform_ue8m0 = True
    infos = [
        SimpleNamespace(name="module.module.decoder.layers.0.self_attention.linear_qkv.weight"),
        SimpleNamespace(name="module.module.online_dflash.fc.weight"),
    ]
    params = [torch.ones(1), torch.ones(1)]

    def fake_convert(_args, _model_name, name, param, _quantization_config, **_kwargs):
        return [(name, param)]

    with patch(
        "slime.backends.megatron_utils.update_weight.hf_weight_iterator_direct.convert_to_hf",
        side_effect=fake_convert,
    ):
        result = iterator._convert_to_hf_named_tensors(params, infos)

    assert [name for name, _ in result] == [infos[0].name]
