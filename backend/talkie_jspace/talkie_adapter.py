"""Adapter from the xlr8harder Transformers conversion to ``LensModel``.

Talkie's converted ``TalkieForCausalLM`` intentionally exposes ``embed``,
``blocks`` and ``lm_head`` at the root.  Its public forward applies final RMS
normalization, whereas a Jacobian lens must hook the unnormalized residual at
each block and apply final RMS normalization only in ``unembed``.  This module
therefore mirrors the short residual-stack portion of the model forward.
"""

from __future__ import annotations

from typing import Any


class TalkieTransformersLensModel:
    """Minimal Anthropic ``LensModel`` implementation for converted Talkie."""

    def __init__(self, causal_lm: Any, tokenizer: Any) -> None:
        core = causal_lm
        if not all(hasattr(core, name) for name in ("embed", "blocks")):
            core = getattr(causal_lm, "model", None)
        if core is None or not all(hasattr(core, name) for name in ("embed", "blocks")):
            raise TypeError("Expected a Talkie model exposing embed and blocks")

        lm_head = getattr(causal_lm, "lm_head", None) or getattr(core, "lm_head", None)
        if lm_head is None:
            raise TypeError("Expected a Talkie causal LM exposing lm_head")

        self._causal_lm = causal_lm
        self._model = core
        self._lm_head = lm_head
        self.tokenizer = tokenizer
        self.layers = core.blocks
        self.n_layers = int(core.config.n_layer)
        self.d_model = int(core.config.n_embd)

        causal_lm.eval()
        for parameter in causal_lm.parameters():
            parameter.requires_grad_(False)

    @property
    def input_device(self):
        return self._model.embed.weight.device

    def encode(self, text: str, *, max_length: int = 512):
        import torch

        try:
            token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            token_ids = self.tokenizer.encode(text)
        token_ids = token_ids[-max_length:]
        if not token_ids:
            raise ValueError("prompt tokenized to an empty sequence")
        return torch.tensor([token_ids], dtype=torch.long, device=self.input_device)

    def forward(self, input_ids):
        import torch
        import torch.nn.functional as F

        batch_size, seq_len = input_ids.shape
        ensure_rotary = getattr(self._model, "_ensure_rotary_embeddings", None)
        if ensure_rotary is not None:
            ensure_rotary(max(seq_len, int(self._model.config.max_position_embeddings)))

        position_ids = torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        cos = self._model.cos[0, position_ids, :, :]
        sin = self._model.sin[0, position_ids, :, :]

        residual = self._model.embed(input_ids)
        residual = F.rms_norm(residual, (residual.shape[-1],))
        embedding_residual = residual
        for block in self.layers:
            residual = block(
                embedding_residual,
                residual,
                (cos, sin),
                attention_mask=None,
            )
        # Deliberately omit the model's final RMS norm; unembed owns it.
        return residual

    def unembed(self, residual):
        import torch.nn.functional as F

        residual = F.rms_norm(residual, (residual.shape[-1],))
        weight = self._lm_head.weight
        logits = F.linear(residual.to(weight.dtype), weight).float()
        scale = float(getattr(self._model.config, "logit_scale", 1.0))
        return logits if scale == 1.0 else logits * scale

