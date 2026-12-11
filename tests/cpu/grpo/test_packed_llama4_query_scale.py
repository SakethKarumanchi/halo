#!/usr/bin/env python
"""Packed rows on the towers whose queries take the llama-4 scale (Mistral 4, Ministral 3). The scale reads
``position_ids``, which a packed row restarts at each row, so one flattened forward scores and trains every row as the
per-row path does: in the online trainers' packed micro-batches and in offline GRPO's packed scoring. A family whose
attention reads row columns (DeepSeek-V4) stays refused."""

import types

import pytest
import torch

import halo.models.segment_markers as segment_markers
from halo.models.moe.family_specs import attention_reads_row_columns, attention_reads_row_positions
from halo.models.segment_markers import SegmentMarkers
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.packed_forward import build_packed_rows
from halo.trainers.grpo.rounds.packed_rules import reject_unpackable_model
from tests.common.length_deal import ragged_round, scoring_host, single_process_accelerator, stacked
from tests.common.models import TINY_MISTRAL4_CONFIG
from tests.common.tiny_models import TINY_MINISTRAL3_VLM_FAMILY, TINY_MOE_FAMILIES, tiny_family_model

_VOCAB = 64
# The scale steps at every multiple of its start; these rows run past several, so a wrong position changes the scale.
_SCALE_START = 4
_ROWS = {
    "ragged": ([9, 2, 6, 1, 12], [7, 3, 10, 2, 9]),
    "one row": ([10], [9]),
    "very short": ([1, 1, 2], [1, 2, 1]),
    "equal lengths": ([6, 6, 6, 6], [8, 8, 8, 8]),
    "long rows": ([3, 40], [57, 20]),
}
# Twice the base's own reorder on these towers, its padded batch against its per-row forward on rows of one prompt
# length, up to the lengths of "long rows": at most 9.5e-7 in a log-prob on both, 4.8e-6 (Mistral 4) and 6.7e-6
# (Ministral 3) in a gradient entry.
_TOL = {
    "mistral4": ({"rtol": 0, "atol": 2e-6}, {"rtol": 0, "atol": 1e-5}),
    "ministral3": ({"rtol": 0, "atol": 2e-6}, {"rtol": 0, "atol": 1.4e-5}),
}


def _mistral4():
    rope = {**TINY_MISTRAL4_CONFIG["rope_parameters"], "original_max_position_embeddings": _SCALE_START}
    torch.manual_seed(0)
    model = tiny_family_model(
        TINY_MOE_FAMILIES["mistral4"],
        overrides={"vocab_size": _VOCAB, "rope_parameters": rope},
    )
    model.config._attn_implementation = "sdpa"
    return model


def _ministral3():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MINISTRAL3_VLM_FAMILY, overrides={"vocab_size": _VOCAB})
    rope = model.config.text_config.rope_parameters
    rope["original_max_position_embeddings"] = _SCALE_START
    model.config.text_config._attn_implementation = "sdpa"
    model.config._attn_implementation = "sdpa"
    return model


_TOWERS = {"mistral4": _mistral4, "ministral3": _ministral3}


def _text_backbone(model):
    return getattr(model.model, "language_model", model.model)


def _backbone_rows(model) -> list:
    """The ``[rows, columns]`` of every forward through the text backbone."""
    shapes = []

    def record(_module, args, kwargs):
        tokens = kwargs.get("input_ids") if kwargs.get("input_ids") is not None else kwargs.get("inputs_embeds")
        shapes.append(tuple(tokens.shape[:2]))

    _text_backbone(model).register_forward_pre_hook(record, with_kwargs=True)
    return shapes


def _batch(case: str = "ragged", seed: int = 3):
    prompts, completions = _ROWS[case]
    return stacked(ragged_round(prompts, completions, vocab=_VOCAB, seed=seed))


def _in_float64(model):
    """``grouped_mm`` has no float64 kernel, so the experts take the eager loop."""
    for module in model.modules():
        if getattr(module, "config", None) is not None:
            module.config._experts_implementation = "eager"
    return model.to(torch.float64)


def _online_scores(model, packed: bool, ids, mask, keep):
    """The online trainers' scorer: ``packed_microbatch_tokens`` sets ``_packs_microbatches``; unset, a row-position
    tower takes the per-row path."""
    host = scoring_host(model, None, chunks=1, accelerator=single_process_accelerator())
    host._packs_microbatches = packed
    host.pad_token_id = 0
    model.zero_grad(set_to_none=True)
    logps, entropies, _ = host._get_per_token_logps_and_entropies(model, ids, mask, keep, compute_entropy=True)
    masked = logps * mask[:, -keep:]
    masked.sum().backward()
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    return masked.detach(), entropies.detach() * mask[:, -keep:], grads


def _offline_scores(model, packed: bool, ids, mask, keep):
    """Offline GRPO's chunked scorer: packed, or each row alone, as the base runs a row-position tower."""
    host = object.__new__(OfflineGRPOTrainer)
    host.model, host.accelerator, host.temperature, host._pp_runner = model, single_process_accelerator(), 1.0, None
    host.args = types.SimpleNamespace(per_device_train_batch_size=1, per_device_eval_batch_size=1)
    host._use_chunked_grpo_logprobs = True
    host._packs_offline_rows = packed
    model.zero_grad(set_to_none=True)
    logps = host._get_per_token_logps(model, ids, mask, keep)
    masked = logps * mask[:, -keep:]
    masked.sum().backward()
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    return masked.detach(), grads


@pytest.fixture
def kernels_present(monkeypatch):
    monkeypatch.setattr(segment_markers, "GDN_SEGMENT_AWARE_BACKENDS", (("causal_conv1d", lambda: True),))


@pytest.mark.parametrize("tower", list(_TOWERS))
def test_a_llama_4_scaled_tower_is_admitted_to_packed_rows(tower, kernels_present):
    model = _TOWERS[tower]()
    assert attention_reads_row_positions(model.config), "a padded batch still forwards it row by row"
    assert not attention_reads_row_columns(model.config)
    reject_unpackable_model(model, "flash_attention_2")


def test_a_family_whose_attention_reads_row_columns_stays_refused(kernels_present):
    model = tiny_family_model(TINY_MOE_FAMILIES["deepseek_v4"])
    assert attention_reads_row_columns(model.config)
    with pytest.raises(ValueError, match="row index"):
        reject_unpackable_model(model, "flash_attention_2")


@pytest.mark.parametrize("case", list(_ROWS))
@pytest.mark.parametrize("tower", list(_TOWERS))
def test_online_packed_micro_batches_score_and_train_as_each_row_alone(tower, case):
    ids, mask, keep = _batch(case)
    model = _TOWERS[tower]()
    assert model.training, "packed micro-batches score only a training forward"
    alone = _online_scores(model, False, ids, mask, keep)
    shapes = _backbone_rows(model)
    packed = _online_scores(model, True, ids, mask, keep)
    assert shapes == [(1, int(mask.sum()))], f"expected one flattened forward of the real tokens: {shapes}"
    logp_tol, grad_tol = _TOL[tower]
    torch.testing.assert_close(packed[0], alone[0], **logp_tol)
    torch.testing.assert_close(packed[1], alone[1], **logp_tol)
    torch.testing.assert_close(packed[2], alone[2], **grad_tol)
    assert alone[0].abs().sum() > 0


@pytest.mark.parametrize("case", list(_ROWS))
@pytest.mark.parametrize("tower", list(_TOWERS))
def test_offline_packed_scoring_scores_and_trains_as_each_row_alone(tower, case):
    ids, mask, keep = _batch(case)
    model = _TOWERS[tower]()
    alone = _offline_scores(model, False, ids, mask, keep)
    shapes = _backbone_rows(model)
    packed = _offline_scores(model, True, ids, mask, keep)
    assert shapes == [(1, int(mask.sum()))], f"expected one flattened forward of the real tokens: {shapes}"
    logp_tol, grad_tol = _TOL[tower]
    torch.testing.assert_close(packed[0], alone[0], **logp_tol)
    torch.testing.assert_close(packed[1], alone[1], **grad_tol)


@pytest.mark.parametrize("tower", list(_TOWERS))
def test_in_float64_packed_and_per_row_agree_to_the_heads_rounding(tower):
    """Both scorers take the log-softmax in fp32, so the bound is twice base's own per-row against padded spread in
    float64 on these towers: 5.8e-7 in a log-prob, 2.4e-6 in a gradient entry."""
    ids, mask, keep = _batch("ragged")
    model = _in_float64(_TOWERS[tower]())
    for score in (_online_scores, _offline_scores):
        alone, packed = score(model, False, ids, mask, keep), score(model, True, ids, mask, keep)
        torch.testing.assert_close(packed[0], alone[0], rtol=0, atol=1.2e-6)
        torch.testing.assert_close(packed[-1], alone[-1], rtol=0, atol=5e-6)


@pytest.mark.parametrize("scorer", ["online", "offline"])
def test_changing_one_rows_tokens_moves_no_other_rows_scores_or_gradient(scorer):
    score = _online_scores if scorer == "online" else _offline_scores
    ids, mask, keep = _batch("ragged")
    victim = 2
    edited = ids.clone()
    edited[victim][mask[victim].bool()] = (edited[victim][mask[victim].bool()] + 7) % _VOCAB
    others = [row for row in range(ids.size(0)) if row != victim]
    model = _mistral4()
    before, after = score(model, True, ids, mask, keep)[0], score(model, True, edited, mask, keep)[0]
    torch.testing.assert_close(after[others], before[others], rtol=0, atol=1e-6)
    assert (after[victim] - before[victim]).abs().max() > 1e-3


@pytest.mark.parametrize("tower", list(_TOWERS))
def test_negative_control_positions_that_run_on_across_rows_change_the_scores(tower):
    """A packed row whose positions did not restart would give later rows another scale and RoPE angle."""
    ids, mask, _ = _batch()
    spans = [(int(row.nonzero()[0]), int(row.nonzero()[-1]) + 1) for row in mask]
    rows = build_packed_rows(ids, spans, [1] * len(spans), SegmentMarkers())
    model = _TOWERS[tower]()
    language = _text_backbone(model)
    with torch.no_grad():
        right = language(input_ids=rows.input_ids, position_ids=rows.position_ids, use_cache=False)
        running = torch.arange(rows.input_ids.size(1)).unsqueeze(0)
        wrong = language(input_ids=rows.input_ids, position_ids=running, use_cache=False)
    tail = slice(sum(_ROWS["ragged"][0][:1] + _ROWS["ragged"][1][:1]), None)
    assert not torch.allclose(right.last_hidden_state[:, tail], wrong.last_hidden_state[:, tail], atol=1e-4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
