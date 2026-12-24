"""Served-capacity equivalence screening for compression applies to local main routes only.

Regression: a 1M-context cloud main made every real summarizer "too small" (or "capacity unknown"),
so compression silently degraded to the deterministic fallback (failure_class=feasibility_skip).
"""
from unittest.mock import patch

import agent.auxiliary_client as aux
from agent.model_metadata import MINIMUM_CONTEXT_LENGTH

LOCAL_SUMMARIZER = {"provider": "custom:served-local-orca", "model": "orca-qfn-electro",
                    "base_url": "http://127.0.0.1:8091/v1", "context_length": 262144}


def _runtime(**fields):
    return patch.object(aux, "_normalize_main_runtime", lambda _rt: dict(fields))


def test_cloud_main_keeps_upstream_floor_and_admits_local_summarizer():
    with _runtime(provider="claude-subscription", model="claude-opus-5-5[1m]", base_url="",
                  context_length=1_000_000), \
            patch.object(aux, "_candidate_context_window", return_value=262144):
        assert aux._task_minimum_context_length("compression") == MINIMUM_CONTEXT_LENGTH
        assert aux._context_too_small(
            LOCAL_SUMMARIZER, LOCAL_SUMMARIZER["provider"], LOCAL_SUMMARIZER["model"],
            aux._task_minimum_context_length("compression"), task="compression", label="pinned summary") is None


def test_cloud_main_with_https_base_url_is_not_local():
    with _runtime(provider="openrouter", model="x", base_url="https://openrouter.ai/api/v1"):
        assert aux._compression_capacity_equivalence_applies() is False
        assert aux._task_minimum_context_length("compression") == MINIMUM_CONTEXT_LENGTH


def test_local_main_unknown_capacity_still_fails_closed():
    with _runtime(provider="custom:served-local-orca", model="orca-qfn-electro",
                  base_url="http://127.0.0.1:8091/v1"):
        assert aux._compression_capacity_equivalence_applies() is True
        note = aux._context_too_small(
            {"provider": "openrouter", "model": "y"}, "openrouter", "y",
            aux._task_minimum_context_length("compression"), task="compression", label="fallback_chain[0]")
        assert note == "fallback_chain[0] (current-main served capacity unknown)"


def test_local_main_unknown_capacity_keeps_the_operators_own_pin():
    with _runtime(provider="custom:served-local-orca", model="orca-qfn-electro",
                  base_url="http://127.0.0.1:8091/v1"):
        assert aux._context_too_small(
            {"provider": "openrouter", "model": "y"}, "openrouter", "y",
            aux._task_minimum_context_length("compression"), task="compression", label="pin",
            operator_pin=True) is None


def test_local_main_requires_served_capacity_equivalence():
    with _runtime(provider="custom:served-local-orca", model="orca-qfn-electro",
                  base_url="http://127.0.0.1:8091/v1", context_length=262144):
        assert aux._task_minimum_context_length("compression") == 262144
        small = {"provider": "custom:other", "model": "z", "base_url": "http://10.0.0.5/v1", "context_length": 131072}
        assert aux._context_too_small(small, "custom:other", "z", 262144, task="compression",
                                      label="fb") == "fb (context too small: 131072<262144)"
