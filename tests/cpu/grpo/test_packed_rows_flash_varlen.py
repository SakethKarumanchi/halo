#!/usr/bin/env python
"""A packed GRPO micro-batch on a flash run reaches attention with its varlen set built once on the host: no attention
layer reads the device, in the forward or in the checkpoint recompute, and log-probs and gradients equal the path that
derives the set in every layer bit for bit."""

from dataclasses import dataclass, replace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers import modeling_flash_attention_utils as flash_utils

from halo.models.attention.selection import VARLEN_ATTN_IMPLEMENTATIONS
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.segment_markers import SegmentMarkers, segment_markers_for
from halo.trainers.grpo import logprob_scoring
from halo.trainers.grpo.packed_forward import build_packed_rows, packed_row_markers
from tests.common.length_deal import ragged_round, scoring_host, single_process_accelerator, stacked
from tests.common.packed_flash_varlen import (
    VARLEN_KEYS,
    AttentionHostReads,
    ReferenceFlash,
    assert_transformers_derivation,
    count_derivations,
    hide_kernels,
    set_attn_implementation,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

FA2 = "flash_attention_2"
_VOCAB = 64
_PROMPTS = [3, 1, 5, 2, 4]
_COMPLETIONS = [4, 2, 1, 5, 3]
# The transformers module globals the flash path binds its kernels to, and the per-layer derivation the test counts.
_FLASH_STATE = (
    "_is_packed_sequence",
    "_prepare_from_posids",
    "_upad_input",
    "_loaded_implementation",
    "_flash_fn",
    "_flash_varlen_fn",
    "_flash_with_kvcache_fn",
    "_pad_fn",
    "_unpad_fn",
    "_process_flash_kwargs_fn",
    "_process_with_kvcache_kwargs_fn",
)
# What transformers reads per attention layer to derive the set from position_ids: the packed-row test's bool and the
# document starts' nonzero.
_DERIVATION_READS = 2


@pytest.fixture
def kernels(monkeypatch) -> ReferenceFlash:
    """Reference kernels bound into transformers' flash path for one test."""
    for name in _FLASH_STATE:
        monkeypatch.setattr(flash_utils, name, getattr(flash_utils, name))
    reference = ReferenceFlash()
    flash_utils._loaded_implementation = FA2
    flash_utils._flash_fn = reference.dense
    flash_utils._flash_varlen_fn = reference.varlen
    flash_utils._flash_with_kvcache_fn = None
    flash_utils._pad_fn = flash_utils._pad_input
    flash_utils._unpad_fn = flash_utils._unpad_input
    flash_utils._process_flash_kwargs_fn = flash_utils._lazy_define_process_function(reference.varlen)
    return reference


def _flash_llama(layers: int) -> LlamaForCausalLM:
    config = LlamaConfig(
        vocab_size=_VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    torch.manual_seed(1234)
    model = LlamaForCausalLM(config).train()
    # After the build: transformers refuses to construct a flash model on the host.
    set_attn_implementation(model.config, FA2)
    return model


@dataclass
class Step:
    logps: torch.Tensor
    grads: dict[str, torch.Tensor]
    forward_reads: list[str]
    forward_derivations: int
    recompute_derivations: int
    max_lengths: set


def _step(kernels: ReferenceFlash, layers: int) -> Step:
    """One packed scoring step under reentrant checkpointing: the host reads inside the backbone's forward, outside
    the kernels, and how often transformers tested the row for packing and derived its set, forward and recompute."""
    model = _flash_llama(layers)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    host = scoring_host(model, None, chunks=4, accelerator=single_process_accelerator())
    host._packs_microbatches = True
    host.pad_token_id = 0
    ids, mask, keep = stacked(ragged_round(_PROMPTS, _COMPLETIONS, vocab=_VOCAB, seed=3))
    reads = AttentionHostReads()
    hide_kernels(reads)
    model.model.forward = reads.scoped(model.model.forward, 1)
    kernels.calls.clear()
    counts = count_derivations()
    with reads:
        logps, _, _ = host._get_per_token_logps_and_entropies(model, ids, mask, keep, compute_entropy=False)
    assert counts["_is_packed_sequence"] == counts["_prepare_from_posids"] and counts["_upad_input"] == 0, counts
    forward_derivations = counts["_prepare_from_posids"]
    logps.sum().backward()
    assert counts["_is_packed_sequence"] == counts["_prepare_from_posids"] and counts["_upad_input"] == 0, counts
    assert kernels.calls and all(call[0] == "varlen" for call in kernels.calls), kernels.calls
    assert all(call[1] == call[2] == kernels.calls[0][1] for call in kernels.calls)
    return Step(
        logps=logps.detach(),
        grads={name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None},
        forward_reads=list(reads.reads),
        forward_derivations=forward_derivations,
        recompute_derivations=counts["_prepare_from_posids"] - forward_derivations,
        max_lengths={type(call[3]) for call in kernels.calls},
    )


def test_no_attention_layer_reads_the_device_for_a_packed_micro_batch(kernels, monkeypatch):
    """With the family's markers alone every layer derives the set again, forward and recompute (the negative
    control); with the set handed over the reads do not grow with depth and the step is the same to the bit."""
    derived = {}
    with monkeypatch.context() as patch:
        patch.setattr(logprob_scoring, "packed_row_markers", segment_markers_for)
        for layers in (2, 4):
            derived[layers] = _step(kernels, layers)
    handed = {layers: _step(kernels, layers) for layers in (2, 4)}
    assert handed[2].forward_reads == handed[4].forward_reads
    for layers, base in derived.items():
        step = handed[layers]
        assert (base.forward_derivations, base.recompute_derivations) == (layers, layers), base
        assert (step.forward_derivations, step.recompute_derivations) == (0, 0), step
        assert len(base.forward_reads) - len(step.forward_reads) == layers * _DERIVATION_READS, base.forward_reads
        assert base.max_lengths == {torch.Tensor} and step.max_lengths == {int}
        assert torch.equal(step.logps, base.logps)
        assert step.grads.keys() == base.grads.keys() and step.grads
        assert all(torch.equal(step.grads[name], grad) for name, grad in base.grads.items())


@pytest.mark.parametrize("attn_implementation", VARLEN_ATTN_IMPLEMENTATIONS)
def test_a_flash_backend_adds_the_varlen_set_to_the_familys_markers(attn_implementation):
    for config in (_flash_llama(2).config, tiny_family_model(TINY_MOE_FAMILIES["lfm2_moe"]).config):
        set_attn_implementation(config, attn_implementation)
        family = segment_markers_for(config)
        assert packed_row_markers(config) == replace(family, cu_seq_lens=True)
    assert family.seq_idx, "the family reads no marker of its own, so the check cannot see one dropped"


@pytest.mark.parametrize("attn_implementation", ["sdpa", "eager", "flex_attention", None])
def test_another_backend_forwards_the_familys_markers_alone(attn_implementation):
    for config in (_flash_llama(2).config, tiny_family_model(TINY_MOE_FAMILIES["lfm2_moe"]).config):
        set_attn_implementation(config, attn_implementation)
        assert packed_row_markers(config) == segment_markers_for(config)
    assert packed_row_markers(_flash_llama(2).config) != SegmentMarkers(), "the flash label changed nothing"


def test_the_handed_set_is_the_one_transformers_derives():
    ids = torch.tensor([[0, 0, 11, 12, 13], [21, 22, 23, 24, 25], [0, 0, 0, 31, 32]])
    rows = build_packed_rows(ids, [(2, 5), (0, 5), (3, 5)], [2, 1, 1], packed_row_markers(_flash_llama(2).config))
    assert set(rows.kwargs) == set(VARLEN_KEYS)
    assert_transformers_derivation(rows.kwargs, rows.position_ids)
    one = build_packed_rows(torch.tensor([[5, 6, 7]]), [(0, 3)], [2], packed_row_markers(_flash_llama(2).config))
    assert one.kwargs == {}
    assert_transformers_derivation(one.kwargs, one.position_ids)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
