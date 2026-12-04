"""Stream B: CultureMERT-95M + LoRA adapters + learnable 13-layer weighted sum."""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModel


class StreamBCultureMERT(nn.Module):
    """Cross-cultural acoustic-modal encoder built on frozen CultureMERT-95M + LoRA."""

    def __init__(
        self,
        backbone_name: str = "ntua-slp/CultureMERT-95M",
        input_sample_rate: int = 16000,
        target_sample_rate: int = 24000,
        freeze_backbone: bool = True,
        use_lora: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.10,
        lora_target_modules: Sequence[str] = ("q_proj", "v_proj"),
        weighted_layer_sum: bool = True,
        window_chunk_size: int = 4,
        gradient_checkpointing: bool = True,
        min_layer_idx: int = 0,
    ) -> None:
        super().__init__()
        self.input_sample_rate = input_sample_rate
        self.target_sample_rate = target_sample_rate
        self.weighted_layer_sum = weighted_layer_sum
        self.window_chunk_size = max(1, int(window_chunk_size))
        self.gradient_checkpointing = gradient_checkpointing
        self.min_layer_idx = max(0, int(min_layer_idx))

        if input_sample_rate != target_sample_rate:
            self.resampler: nn.Module | None = torchaudio.transforms.Resample(
                orig_freq=input_sample_rate, new_freq=target_sample_rate
            )
        else:
            self.resampler = None

        cfg = AutoConfig.from_pretrained(backbone_name, trust_remote_code=True)
        cfg.output_hidden_states = True
        cfg.return_dict = True
        # Disable LayerDrop so all 12 transformer layers always run and hooks capture all 13 states
        cfg.layerdrop = 0.0
        backbone = AutoModel.from_pretrained(
            backbone_name, config=cfg, trust_remote_code=True
        )

        if freeze_backbone:
            for p in backbone.parameters():
                p.requires_grad = False

        if use_lora:
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=list(lora_target_modules),
            )
            self.backbone = get_peft_model(backbone, lora_cfg)
        else:
            self.backbone = backbone

        self.hidden_size = int(cfg.hidden_size)
        self.num_states = int(cfg.num_hidden_layers) + 1  # embed + 12 transformer layers
        self.layer_weights = nn.Parameter(torch.zeros(self.num_states))

    def normalized_layer_weights(self) -> torch.Tensor:
        """Compute softmax layer weights with optional lower-layer masking."""
        logits = self.layer_weights
        if self.min_layer_idx > 0 and self.min_layer_idx < self.num_states:
            mask = torch.arange(self.num_states, device=logits.device) < self.min_layer_idx
            logits = logits.masked_fill(mask, float("-inf"))
        return F.softmax(logits, dim=0)

    def _normalize_utterance(self, wav_24k: torch.Tensor) -> torch.Tensor:
        """Apply zero-mean, unit-variance normalization per audio window."""
        mean = wav_24k.mean(dim=-1, keepdim=True)
        std = wav_24k.std(dim=-1, keepdim=True).clamp(min=1e-5)
        return (wav_24k - mean) / std

    def _forward_chunk(self, wav_chunk: torch.Tensor) -> torch.Tensor:
        """Run CultureMERT on a small chunk of windows and aggregate layers."""
        base = (
            self.backbone.get_base_model()
            if hasattr(self.backbone, "get_base_model")
            else self.backbone
        )
        captured: List[torch.Tensor] = []

        def pre_hook(_mod, inp):
            captured.append(inp[0])

        def post_hook(_mod, _inp, out):
            captured.append(out[0] if isinstance(out, tuple) else out)

        handles = [base.encoder.layers[0].register_forward_pre_hook(pre_hook)]
        handles += [layer.register_forward_hook(post_hook) for layer in base.encoder.layers]
        try:
            outputs = self.backbone(
                input_values=wav_chunk, output_hidden_states=True, return_dict=True
            )
        finally:
            for h in handles:
                h.remove()

        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is None or len(hidden_states) != self.num_states:
            hidden_states = captured

        if self.weighted_layer_sum and len(hidden_states) == self.num_states:
            stacked = torch.stack(list(hidden_states), dim=0)  # (13, n_c, T, 768)
            norm_w = self.normalized_layer_weights().view(-1, 1, 1, 1)
            fused_seq = (norm_w.to(dtype=stacked.dtype) * stacked).sum(dim=0)
        else:
            fused_seq = outputs.last_hidden_state

        return fused_seq.mean(dim=1)  # (n_c, 768)

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        """Extract window-level embeddings `(N, 768)` from `(N, L)` waveforms."""
        n_win = waveforms.shape[0]
        chunks: List[torch.Tensor] = []
        for start in range(0, n_win, self.window_chunk_size):
            end = min(n_win, start + self.window_chunk_size)
            raw_chunk = waveforms[start:end]
            with torch.no_grad():
                wav_24k = self.resampler(raw_chunk) if self.resampler is not None else raw_chunk
                chunk = self._normalize_utterance(wav_24k)
            if self.training and self.gradient_checkpointing:
                # Re-enable grad tracking cleanly with use_reentrant=False
                emb = checkpoint(self._forward_chunk, chunk, use_reentrant=False)
            else:
                emb = self._forward_chunk(chunk)
            chunks.append(emb)

        return torch.cat(chunks, dim=0)
