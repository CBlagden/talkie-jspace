"""Validation for the small JSON contract shared with the frontend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from .manifest import ModelSpec, get_model_spec

Mode = Literal["jacobian", "logit", "diff"]


class RequestError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class AnalyzeRequest:
    model_id: str
    prompt: str
    mode: Mode
    source_layers: tuple[int, ...]
    top_k: int
    max_new_tokens: int
    filter_non_word_tokens: bool


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RequestError(f"{name} must be an integer")
    return value


def parse_analyze_request(payload: dict[str, Any]) -> tuple[AnalyzeRequest, ModelSpec]:
    if not isinstance(payload, dict):
        raise RequestError("input must be a JSON object")

    model_id = payload.get("modelId")
    if not isinstance(model_id, str) or not model_id:
        raise RequestError("modelId is required")
    try:
        spec = get_model_spec(model_id)
    except ValueError as exc:
        raise RequestError(str(exc)) from exc

    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise RequestError("prompt must be a non-empty string")
    if len(prompt) > 20_000:
        raise RequestError("prompt is too long (maximum 20,000 characters)")

    mode = payload.get("mode", "jacobian")
    if mode not in {"jacobian", "logit", "diff"}:
        raise RequestError("mode must be one of: jacobian, logit, diff")

    requested_layers = payload.get("sourceLayers")
    if requested_layers is None:
        layers = spec.source_layers
    else:
        if not isinstance(requested_layers, list) or not requested_layers:
            raise RequestError("sourceLayers must be a non-empty array")
        layers = tuple(sorted({_integer(layer, "sourceLayers[]") for layer in requested_layers}))
        unknown = sorted(set(layers) - set(spec.source_layers))
        if unknown:
            raise RequestError(
                f"sourceLayers {unknown} are unavailable; fitted layers are {list(spec.source_layers)}"
            )

    top_k = _integer(payload.get("topK", 5), "topK")
    if not 1 <= top_k <= 20:
        raise RequestError("topK must be between 1 and 20")

    max_new_tokens = _integer(payload.get("maxNewTokens", 24), "maxNewTokens")
    if not 0 <= max_new_tokens <= 64:
        raise RequestError("maxNewTokens must be between 0 and 64")

    filter_non_word_tokens = payload.get("filterNonWordTokens", True)
    if not isinstance(filter_non_word_tokens, bool):
        raise RequestError("filterNonWordTokens must be a boolean")

    return (
        AnalyzeRequest(
            model_id=spec.model_id,
            prompt=prompt,
            mode=mode,
            source_layers=layers,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            filter_non_word_tokens=filter_non_word_tokens,
        ),
        spec,
    )
