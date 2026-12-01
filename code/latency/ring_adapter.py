"""PPG-only adaptation of Ring-BP (Liu et al., AICAS 2025).

Reference: DOI 10.1109/AICAS64808.2025.11173101, Section III-A and
Figure 1. The paper specifies an EfficientStyleNet temporal encoder, an
STFT-image MobileNetV3-Small encoder, and two cross-attention directions.
Demographic and BP_LEVEL inputs from the original method are omitted here.
The only model input is a PPG waveform; outputs are SBP and DBP in mmHg.

Explicit reproduction choices for details not specified in the paper:

* Reuse this benchmark's EfficientStyleNet1D stages and gated ECA blocks,
  with a 256-channel final convolution; remove its global pool and BP head.
  This is an architectural adaptation, not verified author source code.
* Use a periodic Hann-window STFT (n_fft=128, win_length=128, hop=32),
  centered with reflection padding, one-sided and without FFT normalization.
  Convert magnitude to log1p, min-max scale each individual spectrogram,
  bilinearly resize to 128 x 128, and replicate it into three channels.
  There are no fitted, batch-wide, or target-label transform statistics.
* Use torchvision's width-1.0 MobileNetV3-Small feature maps with weights=None;
  retain spatial tokens and discard its classifier and global pool.
* Project each token stream to 128 dimensions and apply a separate per-token
  LayerNorm to each stream. Use two independent 4-head attention modules with
  no positional embedding or residual connection. Q=time/KV=image and
  Q=image/KV=time; mean-pool each attended stream, concatenate, apply a third
  LayerNorm, and use one linear two-output BP head. Attention and head dropout
  default to zero. The three affine LayerNorms use eps=1e-5 by default.

The LayerNorms are a bounded numerical-stability choice for reconstruction
attempt 2, following non-finite loss in attempt 1; that observation does not
establish the root cause. The paper does not specify these normalization
layers. Their parameters intentionally make attempt-1 and attempt-2 state
dictionaries incompatible under strict loading; never load them partially.

These choices are configurable below. They do not establish equivalence to
the paper's reported 3.375 million parameters or its personalized results.
Torchvision is imported only when this model is constructed; pretrained
weights are never requested or downloaded.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from models.adapters.efficientnet import DEFAULT_LAYER_CONFIGS, EfficientStyleNet1D


def _mobilenet_features(width_mult: float) -> tuple[torch.nn.Module, int]:
    """Import the optional image backbone without affecting other adapters."""
    try:
        from torchvision.models import mobilenet_v3_small
    except (ImportError, RuntimeError, OSError) as exc:
        raise ImportError(
            "Ring-BP requires torchvision compatible with the installed torch version. "
            "Install a matching torchvision build; this adapter always uses weights=None "
            "and never downloads pretrained weights."
        ) from exc
    backbone = mobilenet_v3_small(weights=None, width_mult=width_mult)
    channels = int(backbone.classifier[0].in_features)
    return backbone.features, channels


class RingBPPPGOnly(torch.nn.Module):
    """Time/frequency PPG fusion with bidirectional cross-attention.

    The defaults above are documented reproduction choices, not published
    layer-level hyperparameters. ``extract_features`` returns concatenated
    pooled attention outputs of size ``2 * attention_dim``. ``fc`` is the
    only BP head, also exposed through ``predict_from_features`` for the
    benchmark's adaptation utilities. Input must be floating ``[B,1,T]``;
    the benchmark uses T=1000. No demographics or BP-level values are accepted.
    """

    def __init__(
        self,
        in_channels: int = 1,
        temporal_layer_configs: Sequence[Sequence[int]] = DEFAULT_LAYER_CONFIGS,
        temporal_feature_dim: int = 256,
        mobile_width_mult: float = 1.0,
        attention_dim: int = 128,
        attention_heads: int = 4,
        attention_dropout: float = 0.0,
        head_dropout: float = 0.0,
        normalization_eps: float = 1e-5,
        stft_n_fft: int = 128,
        stft_hop_length: int = 32,
        stft_win_length: int | None = None,
        stft_center: bool = True,
        spectrogram_size: Sequence[int] = (128, 128),
        num_outputs: int = 2,
    ) -> None:
        super().__init__()
        if in_channels != 1 or num_outputs != 2:
            raise ValueError("Ring-BP PPG-only requires in_channels=1 and num_outputs=2 (SBP, DBP).")
        if attention_dim < 1 or attention_heads < 1 or attention_dim % attention_heads:
            raise ValueError("attention_dim must be positive and divisible by positive attention_heads.")
        if temporal_feature_dim < 1 or mobile_width_mult <= 0:
            raise ValueError("temporal_feature_dim and mobile_width_mult must be positive.")
        if not 0 <= attention_dropout < 1 or not 0 <= head_dropout < 1:
            raise ValueError("attention_dropout and head_dropout must be in [0, 1).")
        if not math.isfinite(normalization_eps) or normalization_eps <= 0:
            raise ValueError("normalization_eps must be finite and positive.")
        window_length = stft_n_fft if stft_win_length is None else stft_win_length
        if stft_n_fft < 2 or stft_hop_length < 1 or not 1 <= window_length <= stft_n_fft:
            raise ValueError("STFT requires n_fft>=2, hop_length>=1, and 1<=win_length<=n_fft.")
        size = tuple(int(side) for side in spectrogram_size)
        if len(size) != 2 or min(size) < 32 or ((size[0] + 31) // 32) * ((size[1] + 31) // 32) <= 1:
            raise ValueError("spectrogram_size must contain two dimensions >=32 and preserve multiple image tokens.")
        stages = tuple(tuple(int(value) for value in stage) for stage in temporal_layer_configs)
        if not stages or any(len(stage) != 4 or any(value < 1 for value in stage) for stage in stages):
            raise ValueError("temporal_layer_configs must contain positive [expand, channels, repeats, stride] stages.")

        self.attention_dim = int(attention_dim)
        self.feature_dim = 2 * self.attention_dim
        self.stft_n_fft = int(stft_n_fft)
        self.stft_hop_length = int(stft_hop_length)
        self.stft_win_length = int(window_length)
        self.stft_center = bool(stft_center)
        self.spectrogram_size = size
        self.register_buffer("stft_window", torch.hann_window(self.stft_win_length), persistent=True)

        # Register only the temporal convolutional trunk. Neither the temporary
        # reference model's classifier nor its global pool becomes a submodule.
        temporal = EfficientStyleNet1D(
            in_channels=1, layer_configs=stages, feature_dim=int(temporal_feature_dim),
            dropout=0.0, num_outputs=2,
        )
        self.temporal_encoder = temporal.encoder[:-1]
        self.frequency_encoder, image_channels = _mobilenet_features(float(mobile_width_mult))
        self.temporal_projection = torch.nn.Linear(int(temporal_feature_dim), self.attention_dim)
        self.frequency_projection = torch.nn.Linear(image_channels, self.attention_dim)
        # Per-token statistics never mix samples or sequence positions. Affine
        # parameters also ensure strict loading rejects the earlier unnormalized
        # reconstruction rather than silently treating it as this architecture.
        self.temporal_norm = torch.nn.LayerNorm(self.attention_dim, eps=float(normalization_eps))
        self.frequency_norm = torch.nn.LayerNorm(self.attention_dim, eps=float(normalization_eps))
        self.temporal_attention = torch.nn.MultiheadAttention(
            self.attention_dim, int(attention_heads), dropout=float(attention_dropout), batch_first=True,
        )
        self.frequency_attention = torch.nn.MultiheadAttention(
            self.attention_dim, int(attention_heads), dropout=float(attention_dropout), batch_first=True,
        )
        self.fusion_norm = torch.nn.LayerNorm(self.feature_dim, eps=float(normalization_eps))
        self.fc = (
            torch.nn.Sequential(torch.nn.Dropout(float(head_dropout)), torch.nn.Linear(self.feature_dim, 2))
            if head_dropout > 0 else torch.nn.Linear(self.feature_dim, 2)
        )

    def _validate_input(self, ppg: torch.Tensor) -> None:
        if ppg.ndim != 3 or ppg.shape[1] != 1 or ppg.shape[0] == 0:
            raise ValueError(f"Expected nonempty PPG shaped [B,1,T], got {tuple(ppg.shape)}.")
        if not ppg.is_floating_point():
            raise ValueError("PPG must be a floating-point tensor.")
        minimum = self.stft_n_fft // 2 + 1 if self.stft_center else self.stft_n_fft
        if ppg.shape[-1] < minimum:
            raise ValueError(f"PPG length must be at least {minimum} for the configured STFT.")

    def make_spectrogram(self, ppg: torch.Tensor) -> torch.Tensor:
        """Derive a differentiable three-channel image independently per window.

        Uses only PPG, with identical behavior in train and eval modes. Half
        precision waveforms use float32 for STFT and return to the input dtype.
        """
        self._validate_input(ppg)
        signal = ppg[:, 0]
        if signal.dtype in (torch.float16, torch.bfloat16):
            signal = signal.float()
        spectrum = torch.stft(
            signal, n_fft=self.stft_n_fft, hop_length=self.stft_hop_length,
            win_length=self.stft_win_length,
            window=self.stft_window.to(device=signal.device, dtype=signal.dtype),
            center=self.stft_center, pad_mode="reflect", normalized=False,
            onesided=True, return_complex=True,
        )
        magnitude = torch.log1p(spectrum.abs())
        lower = magnitude.amin(dim=(-2, -1), keepdim=True)
        span = (magnitude.amax(dim=(-2, -1), keepdim=True) - lower).clamp_min(
            torch.finfo(magnitude.dtype).eps
        )
        image = F.interpolate(
            ((magnitude - lower) / span).unsqueeze(1), size=self.spectrogram_size,
            mode="bilinear", align_corners=False,
        )
        return image.expand(-1, 3, -1, -1).contiguous().to(dtype=ppg.dtype)

    def extract_features(self, ppg: torch.Tensor) -> torch.Tensor:
        self._validate_input(ppg)
        time = self.temporal_encoder(ppg).transpose(1, 2)
        image = self.frequency_encoder(self.make_spectrogram(ppg)).flatten(2).transpose(1, 2)
        if time.shape[1] < 2 or image.shape[1] < 2:
            raise ValueError("Both Ring-BP attention streams require multiple tokens; adjust length/strides/image size.")
        return self._fuse_projected_tokens(self.temporal_projection(time), self.frequency_projection(image))

    def _fuse_projected_tokens(self, time: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        """Normalize projected tokens, cross-attend, and normalize pooled fusion.

        Both inputs have final dimension ``attention_dim``. Keeping this step
        separate permits numerical stress checks without manufacturing extreme
        raw PPG values that violate the benchmark's normalized input contract.
        """
        time = self.temporal_norm(time)
        image = self.frequency_norm(image)
        # Figure 1's upper direction queries image K/V with temporal Q;
        # its lower direction queries temporal K/V with image Q.
        time_context, _ = self.temporal_attention(time, image, image, need_weights=False)
        image_context, _ = self.frequency_attention(image, time, time, need_weights=False)
        pooled = torch.cat((time_context.mean(dim=1), image_context.mean(dim=1)), dim=1)
        return self.fusion_norm(pooled)

    def predict_from_features(self, features: torch.Tensor) -> torch.Tensor:
        return self.fc(features)

    def forward(self, ppg: torch.Tensor) -> torch.Tensor:
        return self.predict_from_features(self.extract_features(ppg))


def build_ringbp(config: dict[str, Any]) -> RingBPPPGOnly:
    """Build the benchmark adaptation without enabling pretrained downloads."""
    params = dict(config)
    pretrained = params.pop("pretrained", False)
    weights = params.pop("weights", None)
    if pretrained or weights is not None:
        raise ValueError("Ring-BP always uses weights=None; pretrained downloads are disabled.")
    return RingBPPPGOnly(**params)
