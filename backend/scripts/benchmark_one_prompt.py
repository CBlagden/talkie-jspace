#!/usr/bin/env python3
"""Measure one canonical J-Space fit iteration without starting prompt two."""

from __future__ import annotations

import gc
import json
import logging
import time
from pathlib import Path

import torch
import jlens.fitting as fitting

from talkie_jspace.fit_lenses import _load_model, _prompt_digest, load_fit_prompts
from talkie_jspace.manifest import get_model_spec
from talkie_jspace.provenance import (
    CORPUS_COUNT,
    CORPUS_PROMPT_SHA256,
    FIT_DIM_BATCH,
    FIT_MAX_SEQ_LEN,
)

MODEL_ID = "talkie-1930-13b-base"
CACHE_DIR = "/workspace/.cache/huggingface"
CHECKPOINT = Path(
    "/workspace/lenses-benchmark-v4/"
    "talkie-1930-13b-base.one-prompt.checkpoint.pt"
)


class StopAfterCheckpoint(Exception):
    """Stop the isolated benchmark after its first durable checkpoint."""


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    CHECKPOINT.unlink(missing_ok=True)

    corpus_started = time.perf_counter()
    prompts, corpus = load_fit_prompts(CACHE_DIR)
    corpus_seconds = time.perf_counter() - corpus_started
    assert len(prompts) == CORPUS_COUNT
    assert corpus["sha256"] == CORPUS_PROMPT_SHA256

    spec = get_model_spec(MODEL_ID)
    model_started = time.perf_counter()
    causal_lm, tokenizer, adapter = _load_model(spec, CACHE_DIR)
    torch.cuda.synchronize()
    model_load_seconds = time.perf_counter() - model_started

    original_jacobian = fitting.jacobian_for_prompt
    original_atomic_save = fitting._atomic_save
    timings: dict[str, float] = {}
    fit_started = 0.0

    def timed_jacobian(*args, **kwargs):
        torch.cuda.synchronize()
        started = time.perf_counter()
        timings["jacobian_start"] = started
        result = original_jacobian(*args, **kwargs)
        torch.cuda.synchronize()
        ended = time.perf_counter()
        timings["jacobian_end"] = ended
        timings["jacobian_seconds"] = ended - started
        return result

    def timed_atomic_save(state, path):
        assert state["n_done"] == 1
        assert state["next_idx"] == 1
        started = time.perf_counter()
        timings["checkpoint_start"] = started
        original_atomic_save(state, path)
        ended = time.perf_counter()
        timings["checkpoint_seconds"] = ended - started
        timings["total_through_checkpoint_seconds"] = ended - fit_started
        raise StopAfterCheckpoint

    fitting.jacobian_for_prompt = timed_jacobian
    fitting._atomic_save = timed_atomic_save
    try:
        fit_started = time.perf_counter()
        try:
            fitting.fit(
                adapter,
                prompts[:1],
                source_layers=spec.source_layers,
                target_layer=spec.target_layer,
                dim_batch=FIT_DIM_BATCH,
                max_seq_len=FIT_MAX_SEQ_LEN,
                checkpoint_path=str(CHECKPOINT),
                checkpoint_every=1,
                resume=False,
            )
            raise RuntimeError("benchmark returned before its first checkpoint")
        except StopAfterCheckpoint:
            pass
    finally:
        fitting.jacobian_for_prompt = original_jacobian
        fitting._atomic_save = original_atomic_save

    result = {
        "model_id": MODEL_ID,
        "canonical_corpus_count_verified": len(prompts),
        "canonical_corpus_sha256": corpus["sha256"],
        "first_prompt_sha256": _prompt_digest(prompts[:1]),
        "dim_batch": FIT_DIM_BATCH,
        "max_seq_len": FIT_MAX_SEQ_LEN,
        "corpus_load_seconds": corpus_seconds,
        "model_load_seconds": model_load_seconds,
        "fit_setup_seconds": timings["jacobian_start"] - fit_started,
        "jacobian_seconds": timings["jacobian_seconds"],
        "post_jacobian_cpu_seconds": (
            timings["checkpoint_start"] - timings["jacobian_end"]
        ),
        "checkpoint_seconds": timings["checkpoint_seconds"],
        "total_through_checkpoint_seconds": timings[
            "total_through_checkpoint_seconds"
        ],
        "checkpoint_bytes": CHECKPOINT.stat().st_size,
    }
    print("BENCHMARK_RESULT=" + json.dumps(result, sort_keys=True), flush=True)

    CHECKPOINT.unlink(missing_ok=True)
    del adapter, tokenizer, causal_lm
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
