import importlib.util
from pathlib import Path


ROOT = Path("/root/hujiajun/SlimeRL")


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _value(args, option):
    return args[args.index(option) + 1]


def test_stage1_contract_starts_from_d5_and_freezes_f32_o4():
    module = _load(ROOT / "scripts/d6_c_build_args.py", "d6_c_build_args")
    args = module.build_args("stage1")

    assert _value(args, "--load").endswith("/d5")
    assert _value(args, "--save").endswith("/d6/c")
    assert _value(args, "--start-rollout-id") == "1"
    assert _value(args, "--num-rollout") == "5"
    assert _value(args, "--rollout-num-gpus") == "4"
    assert _value(args, "--rollout-batch-size") == "256"
    assert _value(args, "--n-samples-per-prompt") == "8"
    assert _value(args, "--online-dflash-forward-chunk-blocks") == "32"
    assert _value(args, "--online-dflash-objective-chunk-blocks") == "4"
    assert _value(args, "--online-dflash-num-anchors") == "64"
    assert _value(args, "--lr") == _value(args, "--min-lr") == "1e-06"
    assert _value(args, "--online-dflash-max-lr") == "0.00015"
    assert _value(args, "--online-dflash-min-lr") == "0.00015"
    assert _value(args, "--save-hf").endswith("/d6/c/pairs/actor_iter_{rollout_id}")
    assert "--override-opt-param-scheduler" in args


def test_stage2_contract_resumes_d6_at_rollout_three_with_d3():
    module = _load(ROOT / "scripts/d6_c_build_args.py", "d6_c_build_args_stage2")
    args = module.build_args("stage2")

    assert _value(args, "--load").endswith("/d6/c")
    assert _value(args, "--save").endswith("/d6/c")
    assert _value(args, "--start-rollout-id") == "3"
    assert _value(args, "--online-dflash-model-path").endswith("/d6/c/pairs/D3")
    assert _value(args, "--sglang-speculative-draft-model-path").endswith("/d6/c/pairs/D3")
    assert "--override-opt-param-scheduler" in args


def test_stage_update_plan_is_disjoint_and_exactly_four_real_updates():
    module = _load(ROOT / "scripts/d6_c_contract.py", "d6_c_contract")

    assert module.stage_rollout_ids("stage1") == (1, 2)
    assert module.stage_rollout_ids("stage2") == (3, 4)
    assert [module.pair_update(value) for value in (1, 2, 3, 4)] == [2, 3, 4, 5]
    assert module.pair_names(1) == ({"actor": "A1", "draft": "D1"}, {"actor": "A2", "draft": "D2"})
    assert module.pair_names(4) == ({"actor": "A4", "draft": "D4"}, {"actor": "A5", "draft": "D5"})


def test_all_mutable_paths_are_inside_d6_c_case():
    module = _load(ROOT / "scripts/d6_c_build_args.py", "d6_c_build_args_paths")
    for stage in ("stage1", "stage2"):
        args = module.build_args(stage)
        assert "/d5/" not in _value(args, "--save") + "/"
        assert "/d5/" not in _value(args, "--save-hf") + "/"
        assert "/d5/" not in _value(args, "--dump-details") + "/"
