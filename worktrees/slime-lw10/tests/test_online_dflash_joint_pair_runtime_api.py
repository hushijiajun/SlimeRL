from __future__ import annotations

from slime.backends.sglang_utils.sglang_engine import SGLangEngine


def test_draft_hot_reload_uses_draft_only_payload():
    engine = object.__new__(SGLangEngine)
    calls = []
    engine._make_request = lambda endpoint, payload: calls.append((endpoint, payload)) or {"success": True}

    result = engine.update_draft_weights_from_disk(
        model_path="/pairs/D1",
        load_format="auto",
        recapture_cuda_graph=True,
        flush_cache=True,
    )

    assert result == {"success": True}
    assert calls == [
        (
            "update_weights_from_disk",
            {
                "model_path": "/pairs/D1",
                "update_draft_only": True,
                "recapture_cuda_graph": True,
                "flush_cache": True,
                "load_format": "auto",
            },
        )
    ]
