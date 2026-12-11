#!/usr/bin/env python
"""A scoring step resolves each model's backbone and output embedding once, and never asks accelerate's
``is_peft_model``, which re-reads peft's package metadata from disk on every call: the resolutions are the uncached
ones, the scores are bit for bit the uncached path's, and a dropped model takes its entries with it."""

import gc
import importlib.metadata
import types
import weakref

import accelerate.utils.other as accelerate_other
import pytest
import torch
from accelerate.utils import is_peft_model
from peft import LoraConfig, get_peft_model

import halo.models.introspection.unwrapping as unwrapping
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model, unwrap_toolkit_wrappers
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.length_deal import ragged_round, single_process_accelerator, stacked, tiny_llama
from tests.common.tiny_models import TINY_MINISTRAL3_VLM_FAMILY, tiny_family_model

_VOCAB = 64
_ROWS = {
    "ragged": ([3, 1, 5, 2, 4, 1, 3], [4, 2, 1, 5, 3, 1, 6]),
    "one row": ([4], [6]),
    "very short": ([1, 1, 2], [1, 2, 1]),
    "equal lengths": ([4, 4, 4, 4], [5, 5, 5, 5]),
    "at the context limit": ([20, 3], [44, 61]),
}


class _ParallelWrapper(torch.nn.Module):
    """What accelerate peels off as a data-parallel wrapper: a module under ``.module``."""

    def __init__(self, module):
        super().__init__()
        self.module = module


def _lora(model):
    return get_peft_model(model, LoraConfig(r=2, target_modules=["q_proj", "v_proj"]))


def _models() -> dict:
    torch.manual_seed(0)
    return {
        "plain": tiny_llama(_VOCAB, 0),
        "peft": _lora(tiny_llama(_VOCAB, 1)),
        "wrapped peft": _ParallelWrapper(_lora(tiny_llama(_VOCAB, 2))),
        "composite": tiny_family_model(TINY_MINISTRAL3_VLM_FAMILY, overrides={"vocab_size": _VOCAB}),
    }


def _uncached_base(model):
    """The resolution through accelerate's test, as it stood."""
    base = unwrap_toolkit_wrappers(model)
    return unwrap_toolkit_wrappers(base.get_base_model()) if is_peft_model(base) else base


def _host(model) -> OfflineGRPOTrainer:
    host = object.__new__(OfflineGRPOTrainer)
    host.model, host.accelerator, host.temperature, host._pp_runner = model, single_process_accelerator(), 1.0, None
    host.args = types.SimpleNamespace(per_device_train_batch_size=1, per_device_eval_batch_size=1)
    host._use_chunked_grpo_logprobs = True
    return host


def _per_row_logps(host, ids, mask, keep) -> torch.Tensor:
    """The chunked per-row scorer: one backbone forward per row, each resolving the backbone."""
    with torch.no_grad():
        logps, _ = host._chunked_completion_logps(host.model, ids, mask, keep, batch_size=1)
    return logps * mask[:, -keep:]


def _batch(case: str):
    prompts, completions = _ROWS[case]
    return stacked(ragged_round(prompts, completions, vocab=_VOCAB, seed=3))


@pytest.mark.parametrize("name", list(_models()))
def test_the_base_model_is_the_one_accelerates_peft_test_resolved(name):
    model = _models()[name]
    assert base_transformers_model(model) is _uncached_base(model)


def test_resolving_a_peft_base_reads_no_package_metadata(monkeypatch):
    """The other callers of :func:`base_transformers_model` (a loss term's config, a weight push) resolve per step."""
    model = _models()["wrapped peft"]
    reads = []
    stock = importlib.metadata.metadata
    monkeypatch.setattr(importlib.metadata, "metadata", lambda *a, **k: reads.append(a) or stock(*a, **k))
    base_transformers_model(model)
    assert reads == []


@pytest.mark.parametrize("name", ["plain", "peft", "composite"])
def test_each_model_keeps_its_own_resolved_backbone_and_head(name):
    models = _models()
    host = _host(models["plain"])
    for model in (models[name], models["plain"], models[name]):
        assert host._resolve_hidden_state_backbone(model) is hidden_state_backbone(model)
    own, other = host._resolve_output_embedding(models[name]), host._resolve_output_embedding(models["plain"])
    assert (own is other) == (name == "plain")


def test_a_scoring_step_reads_no_package_metadata_and_walks_no_tree(monkeypatch):
    model = _models()["peft"]
    host = _host(model)
    ids, mask, keep = _batch("ragged")
    _per_row_logps(host, ids, mask, keep)
    metadata, walks = [], []
    stock_metadata, stock_extract = importlib.metadata.metadata, accelerate_other.extract_model_from_parallel
    monkeypatch.setattr(importlib.metadata, "metadata", lambda *a, **k: metadata.append(a) or stock_metadata(*a, **k))
    for owner in (accelerate_other, unwrapping):
        monkeypatch.setattr(
            owner,
            "extract_model_from_parallel",
            lambda m, *a, **k: walks.append(k.get("recursive", False)) or stock_extract(m, *a, **k),
        )
    _per_row_logps(host, ids, mask, keep)
    assert metadata == [], f"{len(metadata)} package-metadata reads in one step"
    assert True not in walks, f"{walks.count(True)} recursive module-tree walks in one step"


@pytest.mark.parametrize("case", list(_ROWS))
def test_the_cached_resolution_scores_as_the_uncached_one(case):
    """A host that resolved before scores bit for bit as a fresh one, whose every call resolves."""
    model = _models()["peft"]
    ids, mask, keep = _batch(case)
    warm = _host(model)
    _per_row_logps(warm, ids, mask, keep)
    assert torch.equal(_per_row_logps(warm, ids, mask, keep), _per_row_logps(_host(model), ids, mask, keep))


@pytest.mark.parametrize("name", ["plain", "peft", "headless"])
def test_a_dropped_model_takes_its_entries_with_it(name):
    """A plain model's backbone is under it, a PEFT model's under its base, and a headless model's is the model
    itself: no entry keeps the model."""
    host = _host(_models()["plain"])
    model = tiny_llama(_VOCAB, 3).model if name == "headless" else _models()[name]
    assert (host._resolve_hidden_state_backbone(model) is model) == (name == "headless")
    if name != "headless":
        host._resolve_output_embedding(model)
    alive = weakref.ref(model)
    del model
    gc.collect()
    assert alive() is None
    assert len(host._hidden_state_backbones) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
