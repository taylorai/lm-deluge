"""Response logs saved by 0.0.178 and earlier still load.

Through 0.0.178, SamplingParams stored `global_effort` as a copy of
`verbosity` (an output setting) and accepted verbosity values outside
low/medium/high. Loading must migrate those fields, while constructing new
SamplingParams stays strict. The fixtures below were written by 0.0.178.
"""

import json

from lm_deluge.api_requests.response import APIResponse
from lm_deluge.config import SamplingParams

# APIResponse.to_dict() output from lm-deluge 0.0.178.
OLD_RESPONSE = json.loads(
    '{"id": 1, "model_internal": "gpt-5-mini", "model_external": "gpt-5-mini", '
    '"region": null, "prompt": {"log_version": 2, "messages": [{"log_version": 2, '
    '"role": "user", "content": [{"type": "text", "text": "hi"}]}]}, '
    '"sampling_params": {"temperature": 1.0, "top_p": 1.0, "json_mode": false, '
    '"max_new_tokens": 2048, "global_effort": "low", "verbosity": "low", '
    '"reasoning_effort": "high", "thinking_budget": null, "logprobs": false, '
    '"top_logprobs": null, "strict_tools": true, "media_resolution": null, '
    '"task_budget": null}, "status_code": 200, "is_error": false, '
    '"error_message": null, "completion": "hello", "content": {"log_version": 2, '
    '"role": "assistant", "content": [{"type": "text", "text": "hello"}]}, '
    '"usage": {"input_tokens": 3, "output_tokens": 1, "cache_read_tokens": 0, '
    '"cache_write_tokens": 0, "cache_write_1h_tokens": 0, "reasoning_tokens": 0, '
    '"total_input_tokens": 3, "total_tokens": 4, "has_cache_hit": false, '
    '"has_cache_write": false}, "finish_reason": null, "stop_reason": "other", '
    '"error_kind": null, "input_transformations": null, "cost": 2.75e-06}'
)

# SamplingParams serialized by 0.0.178 for global_effort="max" and
# verbosity="minimal" (both mirrored into the other field).
OLD_MAX = {"global_effort": "max", "verbosity": "max", "reasoning_effort": None}
OLD_MINIMAL = {
    "global_effort": "minimal",
    "verbosity": "minimal",
    "reasoning_effort": None,
}


def test_old_response_log_loads() -> None:
    resp = APIResponse.from_dict(OLD_RESPONSE)
    sp = resp.sampling_params
    # global_effort was a verbosity copy, not a reasoning setting.
    assert sp.reasoning_effort == "high", sp
    assert sp.verbosity == "low", sp
    assert resp.completion == "hello"


def test_old_verbosity_values_map_to_nearest() -> None:
    sp = SamplingParams.from_serialized(OLD_MAX)
    assert (sp.verbosity, sp.reasoning_effort) == ("high", "default"), sp
    sp = SamplingParams.from_serialized(OLD_MINIMAL)
    assert (sp.verbosity, sp.reasoning_effort) == ("low", "default"), sp
    # global_effort alone (verbosity missing) still means verbosity in old logs.
    sp = SamplingParams.from_serialized({"global_effort": "medium"})
    assert (sp.verbosity, sp.reasoning_effort) == ("medium", "default"), sp


def test_current_logs_round_trip() -> None:
    sp = SamplingParams(reasoning_effort="low", verbosity="medium")
    assert SamplingParams.from_serialized(sp.model_dump()) == sp


def test_construction_stays_strict() -> None:
    for bad in ({"verbosity": "max"}, {"global_effort": "low", "effort": "high"}):
        try:
            SamplingParams(**bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"SamplingParams accepted {bad}")


if __name__ == "__main__":
    test_old_response_log_loads()
    test_old_verbosity_values_map_to_nearest()
    test_current_logs_round_trip()
    test_construction_stays_strict()
    print("All legacy sampling params tests passed.")
