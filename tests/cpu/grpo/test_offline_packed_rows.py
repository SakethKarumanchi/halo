#!/usr/bin/env python
"""Offline GRPO's packed scoring on a CPU Llama: one flattened forward scores and trains every row as the base's padded
batch and per-row paths do, a row's tokens move no other row, and the trainer packs only where the packed-row rules and
the EP dispatch ceiling allow."""

import logging
import types

import pytest
import torch

from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.length_deal import ragged_round, single_process_accelerator, stacked, tiny_llama

_VOCAB = 64
# The base's own reorder on these rows, its padded batch against its per-row forward, is at most 9.5e-7 on a log-prob
# and 1.4e-6 on a gradient entry at fp32; base against itself is 0. Twice that bounds the packed path.
_LOGP_TOL = {"rtol": 0, "atol": 2e-6}
_GRAD_TOL = {"rtol": 0, "atol": 3e-6}
# (prompt lengths, completion lengths); tiny_llama's context is 64 positions.
_ROWS = {
    "ragged": ([3, 1, 5, 2, 4, 1, 3], [4, 2, 1, 5, 3, 1, 6]),
    "one row": ([4], [6]),
    "very short": ([1, 1, 2], [1, 2, 1]),
    "equal lengths": ([4, 4, 4, 4], [5, 5, 5, 5]),
    "at the context limit": ([20, 3], [44, 61]),
}


def _host(model, *, chunked: bool, packed: bool) -> OfflineGRPOTrainer:
    host = object.__new__(OfflineGRPOTrainer)
    host.model, host.accelerator, host.temperature, host._pp_runner = model, single_process_accelerator(), 1.0, None
    host.args = types.SimpleNamespace(per_device_train_batch_size=1, per_device_eval_batch_size=1)
    host._use_chunked_grpo_logprobs = chunked
    host._packs_offline_rows = packed
    return host


def _scored(host, ids, mask, keep, *, rows_alone: bool = False, rows: list[int] | None = None):
    """Masked log-probs, and the gradient of their sum over ``rows`` (all rows by default)."""
    model = host.model
    model.zero_grad(set_to_none=True)
    if rows_alone:
        logps, _ = host._chunked_completion_logps(model, ids, mask, keep, batch_size=1)
    else:
        logps = host._get_per_token_logps(model, ids, mask, keep)
    masked = logps * mask[:, -keep:].to(logps.dtype)
    masked[rows if rows is not None else slice(None)].sum().backward()
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    return masked.detach(), grads


def _batch(case: str, seed: int = 3):
    prompts, completions = _ROWS[case]
    return stacked(ragged_round(prompts, completions, vocab=_VOCAB, seed=seed))


def _counting_backbone_calls(model) -> list:
    calls, forward = [], model.model.forward
    model.model.forward = lambda *args, **kwargs: calls.append(kwargs["input_ids"].shape) or forward(*args, **kwargs)
    return calls


@pytest.mark.parametrize("case", list(_ROWS))
def test_the_full_logits_path_scores_and_trains_as_the_padded_batch(case):
    ids, mask, keep = _batch(case)
    model = tiny_llama(_VOCAB, 0)
    base = _scored(_host(model, chunked=False, packed=False), ids, mask, keep)
    calls = _counting_backbone_calls(model)
    packed = _scored(_host(model, chunked=False, packed=True), ids, mask, keep)
    assert calls == [torch.Size([1, int(mask.sum())])], f"expected one flattened forward of the real tokens: {calls}"
    torch.testing.assert_close(packed[0], base[0], **_LOGP_TOL)
    torch.testing.assert_close(packed[1], base[1], **_GRAD_TOL)
    assert base[0].abs().sum() > 0 and base[1].abs().sum() > 0


@pytest.mark.parametrize("case", list(_ROWS))
def test_the_chunked_path_scores_and_trains_as_each_row_alone(case):
    ids, mask, keep = _batch(case)
    model = tiny_llama(_VOCAB, 0)
    base = _scored(_host(model, chunked=True, packed=False), ids, mask, keep, rows_alone=True)
    calls = _counting_backbone_calls(model)
    packed = _scored(_host(model, chunked=True, packed=True), ids, mask, keep)
    assert calls == [torch.Size([1, int(mask.sum())])], f"expected one flattened forward of the real tokens: {calls}"
    torch.testing.assert_close(packed[0], base[0], **_LOGP_TOL)
    torch.testing.assert_close(packed[1], base[1], **_GRAD_TOL)


@pytest.mark.parametrize("case", ["ragged", "very short", "at the context limit"])
def test_in_float64_the_packed_path_agrees_with_the_base_to_rounding(case):
    """Prompts of equal length, so no row is left-padded: the padded batch then runs every row at the positions the
    packed row restarts to, and RoPE's fp32 angles are the same on both sides."""
    _, completions = _ROWS[case]
    prompts = [max(_ROWS[case][0])] * len(completions)
    ids, mask, keep = stacked(ragged_round(prompts, completions, vocab=_VOCAB, seed=5))
    model = tiny_llama(_VOCAB, 0).double()
    base = _scored(_host(model, chunked=False, packed=False), ids, mask, keep)
    packed = _scored(_host(model, chunked=False, packed=True), ids, mask, keep)
    torch.testing.assert_close(packed[0], base[0], rtol=0, atol=1e-12)
    torch.testing.assert_close(packed[1], base[1], rtol=0, atol=1e-12)
    # The chunked head scores in fp32 whatever the model's dtype, so it agrees to fp32 rounding (one ulp here).
    rows_alone = _scored(_host(model, chunked=True, packed=False), ids, mask, keep, rows_alone=True)
    chunked = _scored(_host(model, chunked=True, packed=True), ids, mask, keep)
    torch.testing.assert_close(chunked[0], rows_alone[0], rtol=0, atol=1e-6)


@pytest.mark.parametrize("chunked", [False, True])
def test_changing_one_rows_tokens_moves_no_other_rows_scores_or_gradient(chunked):
    ids, mask, keep = _batch("ragged")
    host = _host(tiny_llama(_VOCAB, 0), chunked=chunked, packed=True)
    victim = 2
    others = [row for row in range(ids.size(0)) if row != victim]
    before = _scored(host, ids, mask, keep, rows=others)
    changed = ids.clone()
    lo = int(mask[victim].nonzero()[0])
    changed[victim, lo:] = (changed[victim, lo:] + 7) % _VOCAB * mask[victim, lo:]
    after = _scored(host, changed, mask, keep, rows=others)
    torch.testing.assert_close(after[0][others], before[0][others], rtol=0, atol=1e-6)
    torch.testing.assert_close(after[1], before[1], rtol=0, atol=1e-6)
    assert (after[0][victim] - before[0][victim]).abs().max() > 1e-3, "the edit must reach the row it changed"


def test_a_row_without_completion_tokens_scores_zero_and_leaves_the_others_alone():
    ids, mask, keep = _batch("ragged")
    mask = mask.clone()
    mask[1, -keep:] = 0
    ids = ids * mask
    model = tiny_llama(_VOCAB, 0)
    base = _scored(_host(model, chunked=False, packed=False), ids, mask, keep)
    packed = _scored(_host(model, chunked=False, packed=True), ids, mask, keep)
    assert packed[0][1].abs().sum() == 0
    torch.testing.assert_close(packed[0], base[0], **_LOGP_TOL)
    torch.testing.assert_close(packed[1], base[1], **_GRAD_TOL)


def _deciding_host(model, *, attn: str = "flash_attention_2", cp: bool = False, ceiling=None, batch: int = 8):
    model.config._attn_implementation = attn
    host = _host(model, chunked=False, packed=False)
    host.parallelism_config = types.SimpleNamespace(
        is_cp_mode=cp, ep_size=8 if ceiling else 1, requires_rdma=bool(ceiling)
    )
    host.args = types.SimpleNamespace(
        per_device_train_batch_size=batch, per_device_eval_batch_size=1, max_prompt_length=512
    )
    host.max_completion_length = 6144
    return host


@pytest.fixture
def decision_log(monkeypatch, caplog):
    """The construction log's account of the choice, as rank 0 writes it."""
    monkeypatch.setattr("halo.trainers.grpo.offline.trainer.is_global_main_process", lambda: True)
    caplog.set_level(logging.INFO, logger="halo.trainers.grpo.offline.trainer")
    return caplog


def test_the_trainer_packs_a_model_the_packed_row_rules_accept(monkeypatch, decision_log):
    monkeypatch.delenv("HALO_OFFLINE_GRPO_PACKED", raising=False)
    assert _deciding_host(tiny_llama(_VOCAB, 0))._resolve_row_packing()
    assert "one packed forward" in decision_log.text


@pytest.mark.parametrize("cause", ["switch", "cp", "pp"])
def test_the_switch_cp_and_pp_keep_the_base_path_and_say_why(cause, monkeypatch, decision_log):
    monkeypatch.delenv("HALO_OFFLINE_GRPO_PACKED", raising=False)
    if cause == "switch":
        monkeypatch.setenv("HALO_OFFLINE_GRPO_PACKED", "0")
    host = _deciding_host(tiny_llama(_VOCAB, 0), cp=cause == "cp")
    if cause == "pp":
        host._pp_runner = object()
    assert not host._resolve_row_packing()
    reason = {"switch": "HALO_OFFLINE_GRPO_PACKED=0", "cp": "context parallelism", "pp": "pipeline parallelism"}
    assert "unpacked" in decision_log.text and reason[cause] in decision_log.text


def test_a_backend_that_attends_across_rows_keeps_the_base_path(monkeypatch, decision_log):
    monkeypatch.delenv("HALO_OFFLINE_GRPO_PACKED", raising=False)
    assert not _deciding_host(tiny_llama(_VOCAB, 0), attn="sdpa")._resolve_row_packing()
    assert "unpacked" in decision_log.text and "sdpa" in decision_log.text


def test_a_batch_that_could_pass_the_dispatch_ceiling_keeps_the_base_path(monkeypatch, decision_log):
    monkeypatch.delenv("HALO_OFFLINE_GRPO_PACKED", raising=False)
    model = tiny_llama(_VOCAB, 0)
    bound = 8 * (512 + 6144)
    monkeypatch.setattr("halo.trainers.grpo.offline.trainer.resolve_dispatch_ceiling", lambda _config: bound - 1)
    assert not _deciding_host(model, ceiling=True)._resolve_row_packing()
    assert "dispatch ceiling" in decision_log.text
    monkeypatch.setattr("halo.trainers.grpo.offline.trainer.resolve_dispatch_ceiling", lambda _config: bound)
    assert _deciding_host(model, ceiling=True)._resolve_row_packing()
    host = _deciding_host(model, ceiling=True)
    host.max_completion_length = None
    assert not host._resolve_row_packing(), "an unbounded completion has no bound below any ceiling"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
