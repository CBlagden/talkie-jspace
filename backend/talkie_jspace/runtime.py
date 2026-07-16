"""Single-resident GPU runtime for generation and J-space analysis."""

from __future__ import annotations

import gc
import os
import re
import threading
import time
import unicodedata
from dataclasses import dataclass
from typing import Any

from .artifacts import validate_lens_artifact
from .manifest import ModelSpec, get_model_spec
from .schema import AnalyzeRequest
from .talkie_adapter import TalkieTransformersLensModel


_ESCAPED_BYTE_LABEL = re.compile(r"\\x[0-9a-fA-F]{2}")


@dataclass(slots=True)
class LoadedModel:
    spec: ModelSpec
    causal_lm: Any
    tokenizer: Any
    adapter: TalkieTransformersLensModel
    lens: Any | None = None
    gpu_jacobians: dict[int, Any] | None = None
    readable_token_masks: dict[tuple[str, int], Any] | None = None
    technical_token_masks: dict[tuple[str, int], Any] | None = None


class RuntimeRegistry:
    """Keep exactly one model on the GPU and serialize inference requests."""

    def __init__(self) -> None:
        self._loaded: LoadedModel | None = None
        self._lock = threading.RLock()
        self.max_analysis_tokens = int(os.environ.get("MAX_ANALYSIS_TOKENS", "128"))

    @property
    def loaded_model_id(self) -> str | None:
        return self._loaded.spec.model_id if self._loaded else None

    def health(self) -> dict[str, object]:
        try:
            import torch

            cuda = torch.cuda.is_available()
            gpu = torch.cuda.get_device_name(0) if cuda else None
        except ImportError:
            cuda, gpu = False, None
        return {
            "ok": True,
            "loadedModelId": self.loaded_model_id,
            "cuda": cuda,
            "gpu": gpu,
            "maxAnalysisTokens": self.max_analysis_tokens,
        }

    def _unload(self) -> None:
        if self._loaded is None:
            return
        self._loaded = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _load(self, spec: ModelSpec) -> LoadedModel:
        if self._loaded and self._loaded.spec.model_id == spec.model_id:
            return self._loaded

        self._unload()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available() and os.environ.get("ALLOW_CPU", "0") != "1":
            raise RuntimeError("A CUDA GPU is required (set ALLOW_CPU=1 only for debugging)")

        cache_dir = os.environ.get(
            "TALKIE_HF_HOME",
            os.environ.get("HF_HOME", "/runpod-volume/.cache/huggingface"),
        )
        device = os.environ.get("TALKIE_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(
            spec.inference_repo,
            revision=spec.inference_revision,
            trust_remote_code=True,
            cache_dir=cache_dir,
        )
        causal_lm = AutoModelForCausalLM.from_pretrained(
            spec.inference_repo,
            revision=spec.inference_revision,
            code_revision=spec.inference_revision,
            trust_remote_code=True,
            cache_dir=cache_dir,
            torch_dtype=torch.bfloat16,
            device_map={"": device},
            low_cpu_mem_usage=True,
        )
        causal_lm.eval()
        adapter = TalkieTransformersLensModel(causal_lm, tokenizer)
        self._loaded = LoadedModel(spec, causal_lm, tokenizer, adapter)
        return self._loaded

    def _ensure_lens(self, loaded: LoadedModel, layers: tuple[int, ...]) -> dict[int, Any]:
        import torch
        from jlens import JacobianLens

        if loaded.lens is None:
            lens_path = loaded.spec.resolve_lens()
            validate_lens_artifact(loaded.spec, lens_path)
            loaded.lens = JacobianLens.load(lens_path)
            if loaded.lens.d_model != loaded.spec.d_model:
                raise ValueError("lens d_model does not match model manifest")
            loaded.gpu_jacobians = {}

        assert loaded.gpu_jacobians is not None
        missing = set(layers) - set(loaded.lens.source_layers)
        if missing:
            raise ValueError(f"lens is missing requested layers {sorted(missing)}")
        for layer in layers:
            if layer not in loaded.gpu_jacobians:
                loaded.gpu_jacobians[layer] = loaded.lens.jacobians[layer].to(
                    device=loaded.adapter.input_device,
                    dtype=torch.float32,
                    non_blocking=True,
                )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return loaded.gpu_jacobians

    @staticmethod
    def _formatted_prompt(loaded: LoadedModel, prompt: str) -> str:
        if not loaded.spec.chat_model or "<|user|>" in prompt:
            return prompt
        apply_template = getattr(loaded.tokenizer, "apply_chat_template", None)
        if apply_template is None:
            return prompt
        return apply_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @staticmethod
    def _decode_piece(tokenizer: Any, token_id: int) -> str:
        return tokenizer.decode([token_id], skip_special_tokens=False)

    @staticmethod
    def _has_escaped_byte_label(piece: str) -> bool:
        """Detect tokenizer labels such as ``\\x80`` without hiding normal slashes."""

        return _ESCAPED_BYTE_LABEL.search(piece) is not None

    @staticmethod
    def _is_readable_piece(piece: str) -> bool:
        """Whether a vocabulary piece can be shown as ordinary text.

        Talkie's byte-level vocabulary contains standalone control bytes and
        UTF-8 fragments. Decoding those pieces in isolation produces either
        invisible controls or U+FFFD. They are valid vocabulary IDs, but they
        are not useful labels in a top-token readout.
        """

        if (
            not piece
            or not piece.strip()
            or "\ufffd" in piece
            or RuntimeRegistry._has_escaped_byte_label(piece)
        ):
            return False
        return not any(unicodedata.category(character) in {"Cc", "Cf"} for character in piece)

    @classmethod
    def _readable_token_flags(cls, tokenizer: Any, vocab_size: int) -> list[bool]:
        special_ids = {
            int(token_id)
            for token_id in (getattr(tokenizer, "all_special_ids", None) or [])
        }
        flags: list[bool] = []
        for token_id in range(vocab_size):
            if token_id in special_ids:
                flags.append(False)
                continue
            try:
                piece = cls._decode_piece(tokenizer, token_id)
            except Exception:  # A padded or otherwise undecodable vocabulary row.
                flags.append(False)
                continue
            flags.append(cls._is_readable_piece(piece))
        return flags

    @classmethod
    def _technical_token_flags(cls, tokenizer: Any, vocab_size: int) -> list[bool]:
        """Exclude escaped-byte labels even when the broader readable filter is off."""

        flags: list[bool] = []
        for token_id in range(vocab_size):
            try:
                piece = cls._decode_piece(tokenizer, token_id)
            except Exception:  # An undecodable row cannot be returned safely.
                flags.append(False)
                continue
            flags.append(not cls._has_escaped_byte_label(piece))
        return flags

    @classmethod
    def _readable_token_mask(
        cls,
        loaded: LoadedModel,
        *,
        vocab_size: int,
        device: Any,
    ) -> Any:
        """Build the readable-vocabulary mask once per loaded tokenizer/device."""

        import torch

        if loaded.readable_token_masks is None:
            loaded.readable_token_masks = {}
        cache_key = (str(device), vocab_size)
        cached = loaded.readable_token_masks.get(cache_key)
        if cached is not None:
            return cached

        flags = cls._readable_token_flags(loaded.tokenizer, vocab_size)
        if sum(flags) < 20:
            raise ValueError("tokenizer has too few readable vocabulary pieces")
        mask = torch.tensor(flags, dtype=torch.bool, device=device)
        loaded.readable_token_masks[cache_key] = mask
        return mask

    @classmethod
    def _technical_token_mask(
        cls,
        loaded: LoadedModel,
        *,
        vocab_size: int,
        device: Any,
    ) -> Any:
        """Build the mandatory escaped-byte exclusion mask once per device."""

        import torch

        if loaded.technical_token_masks is None:
            loaded.technical_token_masks = {}
        cache_key = (str(device), vocab_size)
        cached = loaded.technical_token_masks.get(cache_key)
        if cached is not None:
            return cached

        flags = cls._technical_token_flags(loaded.tokenizer, vocab_size)
        if not any(flags):
            raise ValueError("tokenizer has no safe vocabulary pieces")
        mask = torch.tensor(flags, dtype=torch.bool, device=device)
        loaded.technical_token_masks[cache_key] = mask
        return mask

    def analyze(self, request: AnalyzeRequest) -> dict[str, object]:
        with self._lock:
            started = time.perf_counter()
            spec = get_model_spec(request.model_id)
            loaded = self._load(spec)
            result = self._analyze_loaded(loaded, request)
            result["timingMs"] = round((time.perf_counter() - started) * 1000)
            return result

    def _analyze_loaded(
        self, loaded: LoadedModel, request: AnalyzeRequest
    ) -> dict[str, object]:
        import torch
        from jlens.hooks import ActivationRecorder

        formatted = self._formatted_prompt(loaded, request.prompt)
        prompt_budget = max(1, self.max_analysis_tokens - request.max_new_tokens)
        input_ids = loaded.adapter.encode(formatted, max_length=prompt_budget)
        completion = ""

        if request.max_new_tokens:
            eos = getattr(loaded.tokenizer, "eos_token_id", None)
            pad = getattr(loaded.tokenizer, "pad_token_id", None)
            if pad is None:
                pad = eos
            with torch.inference_mode():
                full_ids = loaded.causal_lm.generate(
                    input_ids,
                    max_new_tokens=request.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=eos,
                    pad_token_id=pad,
                )
            generated = full_ids[0, input_ids.shape[1] :]
            completion = loaded.tokenizer.decode(generated, skip_special_tokens=True)
        else:
            full_ids = input_ids

        if full_ids.shape[1] > self.max_analysis_tokens:
            full_ids = full_ids[:, -self.max_analysis_tokens :]

        layers = request.source_layers
        gpu_jacobians = None
        if request.mode in {"jacobian", "diff"}:
            gpu_jacobians = self._ensure_lens(loaded, layers)

        with torch.inference_mode(), ActivationRecorder(loaded.adapter.layers, at=layers) as recorder:
            loaded.adapter.forward(full_ids)
            activations = {layer: recorder.activations[layer].detach()[0] for layer in layers}

        token_ids = [int(token_id) for token_id in full_ids[0].tolist()]
        tokens: list[dict[str, object]] = [
            {
                "position": position,
                "text": self._decode_piece(loaded.tokenizer, token_id),
                "tokenId": token_id,
                "layers": [],
            }
            for position, token_id in enumerate(token_ids)
        ]

        selection_mask = None
        for layer in layers:
            residual = activations[layer]
            plain_logits = None
            if request.mode in {"logit", "diff"}:
                plain_logits = loaded.adapter.unembed(residual)

            if request.mode in {"jacobian", "diff"}:
                assert gpu_jacobians is not None
                # Upstream JLens applies the transport in fp32.  Keeping the
                # fitted fp16 matrices as fp32 here avoids a lossy bf16 cast.
                transported = residual.float() @ gpu_jacobians[layer].T
                jacobian_logits = loaded.adapter.unembed(transported)
            else:
                jacobian_logits = None

            probability_delta = request.mode == "diff"
            if request.mode == "jacobian":
                assert jacobian_logits is not None
                scores = jacobian_logits
            elif request.mode == "logit":
                assert plain_logits is not None
                scores = plain_logits
            else:
                assert jacobian_logits is not None and plain_logits is not None
                # A softmax over logit differences is not a probability
                # distribution.  Diff mode instead ranks the actual change in
                # token probability induced by the Jacobian transport.
                scores = torch.softmax(jacobian_logits, dim=-1) - torch.softmax(
                    plain_logits, dim=-1
                )

            if selection_mask is None:
                mask_builder = (
                    self._readable_token_mask
                    if request.filter_non_word_tokens
                    else self._technical_token_mask
                )
                selection_mask = mask_builder(
                    loaded,
                    vocab_size=int(scores.shape[-1]),
                    device=scores.device,
                )

            # Filtering changes only which candidates are returned. For
            # probability modes, normalization remains over the original full
            # vocabulary so filtering never inflates the reported probability.
            if probability_delta:
                log_normalizer = None
            else:
                log_normalizer = torch.logsumexp(scores, dim=-1, keepdim=True)
            selection_scores = (
                scores.masked_fill(~selection_mask, float("-inf"))
                if selection_mask is not None
                else scores
            )
            top_values, top_ids = torch.topk(
                selection_scores,
                k=request.top_k,
                dim=-1,
            )
            if probability_delta:
                top_metrics = top_values
            else:
                assert log_normalizer is not None
                top_metrics = torch.exp(top_values - log_normalizer)

            top_ids_cpu = top_ids.tolist()
            metrics_cpu = top_metrics.tolist()
            for position, token in enumerate(tokens):
                predictions = []
                for rank, (prediction_id, metric) in enumerate(
                    zip(top_ids_cpu[position], metrics_cpu[position], strict=True),
                    start=1,
                ):
                    prediction = {
                        "token": self._decode_piece(loaded.tokenizer, int(prediction_id)),
                        "tokenId": int(prediction_id),
                        "rank": rank,
                    }
                    metric_name = "probabilityDelta" if probability_delta else "probability"
                    prediction[metric_name] = round(float(metric), 8)
                    predictions.append(prediction)
                token["layers"].append({"layer": layer, "predictions": predictions})

            del scores, selection_scores, top_values, top_ids, top_metrics
            if plain_logits is not None:
                del plain_logits
            if jacobian_logits is not None:
                del jacobian_logits

        return {
            "modelId": loaded.spec.model_id,
            "prompt": request.prompt,
            "completion": completion,
            "mode": request.mode,
            "tokenFilter": "readable" if request.filter_non_word_tokens else "escaped-bytes",
            "technicalTokensHidden": True,
            "sourceLayers": list(layers),
            "targetLayer": loaded.spec.target_layer,
            "tokens": tokens,
            "timingMs": 0,
            "warning": loaded.spec.content_warning,
        }
