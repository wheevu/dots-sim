"""Temporal representation encoders for dot trajectory data.

All encoders share one forward contract:

    forward(features, valid_mask) -> EncoderOutput

where ``features`` is ``[B, L, F]`` float and ``valid_mask`` is ``[B, L]`` bool
with ``True`` for real (non-padding) tokens. Every encoder produces:

    - ``sequence`` : ``[B, L, d_model]`` per-timestep representation, and
    - ``embedding`` : ``[B, embedding_dim]`` fixed-width pooled representation.

The data/schema layer (sibling package) owns the canonical feature column names.
Sensor/action feature indices are always derived from column names at runtime;
they are never hardcoded into tensors. See :func:`resolve_feature_indices`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class EncoderConfig:
    input_dim: int
    d_model: int = 64
    nhead: int = 4
    num_layers: int = 2
    dim_feedforward: int = 128
    dropout: float = 0.1
    embedding_dim: int = 64
    max_length: int = 128
    positional: str = "sinusoidal"  # 'sinusoidal' | 'learnable'

    def validate(self) -> None:
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if self.d_model <= 0 or self.embedding_dim <= 0:
            raise ValueError("d_model and embedding_dim must be positive")
        if self.d_model % self.nhead != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by nhead ({self.nhead})"
            )
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")
        if self.positional not in ("sinusoidal", "learnable"):
            raise ValueError("positional must be 'sinusoidal' or 'learnable'")


@dataclass
class EncoderOutput:
    sequence: torch.Tensor  # [B, L, d_model]
    embedding: torch.Tensor  # [B, embedding_dim]


class PredictionOutput(dict):
    """Mapping of heads that also exposes the encoder representation."""
    def __init__(self, embedding, sequence, **heads):
        super().__init__(**heads)
        self.embedding = embedding
        self.sequence = sequence


# --------------------------------------------------------------------------- #
# Positional encodings
# --------------------------------------------------------------------------- #
class _SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_length: int):
        super().__init__()
        pe = torch.zeros(max_length, d_model)
        position = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # [1, max_length, d_model] so it broadcasts over [B, L, d_model]
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.size(1)
        return x + self.pe[:, :length]


class _LearnablePositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_length: int):
        super().__init__()
        self.pe = nn.Parameter(torch.zeros(1, max_length, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.size(1)
        return x + self.pe[:, :length]


# --------------------------------------------------------------------------- #
# Schema helper
# --------------------------------------------------------------------------- #
def resolve_feature_indices(
    primary_feature_columns: Sequence[str],
    sensor_columns: Sequence[str],
    action_columns: Sequence[str],
) -> "tuple[List[int], List[int]]":
    """Return (sensor_indices, action_indices) by name lookup.

    Indices are searched within ``primary_feature_columns``. This keeps the
    model agnostic to the exact column ordering chosen by the data layer.
    """
    col_to_idx = {name: i for i, name in enumerate(primary_feature_columns)}
    sensor_indices: List[int] = []
    for name in sensor_columns:
        if name not in col_to_idx:
            raise KeyError(
                f"Sensor column {name!r} not found in primary_feature_columns"
            )
        sensor_indices.append(col_to_idx[name])
    action_indices: List[int] = []
    for name in action_columns:
        if name not in col_to_idx:
            raise KeyError(
                f"Action column {name!r} not found in primary_feature_columns"
            )
        action_indices.append(col_to_idx[name])
    if not sensor_indices:
        raise ValueError("No sensor columns resolved")
    if not action_indices:
        raise ValueError("No action columns resolved")
    return sensor_indices, action_indices


# --------------------------------------------------------------------------- #
# Encoder registry (used by checkpoints.reconstruct_model)
# --------------------------------------------------------------------------- #
MODEL_REGISTRY: Dict[str, type] = {}


def register_model(cls):
    MODEL_REGISTRY[cls.__name__] = cls
    return cls


# --------------------------------------------------------------------------- #
# Transformer encoder
# --------------------------------------------------------------------------- #
@register_model
class TemporalTransformerEncoder(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        config = EncoderConfig(**asdict(config))  # defensive copy
        config.validate()
        self.config = config

        self.input_proj = nn.Linear(config.input_dim, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        if config.positional == "sinusoidal":
            self.pos_encoder = _SinusoidalPositionalEncoding(
                config.d_model, config.max_length
            )
        else:
            self.pos_encoder = _LearnablePositionalEncoding(
                config.d_model, config.max_length
            )
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=config.num_layers)
        self.embedding_proj = nn.Linear(config.d_model, config.embedding_dim)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _check_valid(self, valid_mask: torch.Tensor) -> None:
        if not valid_mask.any(dim=1).all():
            raise ValueError(
                "TemporalTransformerEncoder.forward: batch contains one or more "
                "samples with zero valid tokens; mean pooling is undefined for an "
                "all-padding sequence. Drop all-padding samples before encoding."
            )

    def forward(
        self, features: torch.Tensor, valid_mask: torch.Tensor
    ) -> EncoderOutput:
        if features.dim() != 3:
            raise ValueError("features must be [B, L, F]")
        b, length, f = features.shape
        if f != self.config.input_dim:
            raise ValueError(
                f"features last dim {f} != configured input_dim "
                f"{self.config.input_dim}"
            )
        if length > self.config.max_length:
            raise ValueError(
                f"sequence length {length} exceeds max_length "
                f"{self.config.max_length}"
            )
        if valid_mask.shape != (b, length):
            raise ValueError("valid_mask must be [B, L]")

        self._check_valid(valid_mask)

        x = self.input_proj(features)
        x = self.pos_encoder(x)
        x = self.dropout(x)

        # Official PyTorch semantics: True means "ignore this position".
        key_padding_mask = ~valid_mask
        sequence = self.transformer(x, src_key_padding_mask=key_padding_mask)

        # Masked mean pool over valid tokens only.
        mask_f = valid_mask.float().unsqueeze(-1)  # [B, L, 1]
        summed = (sequence * mask_f).sum(dim=1)
        counts = mask_f.sum(dim=1).clamp(min=1.0)
        pooled = summed / counts  # [B, d_model]
        embedding = self.embedding_proj(pooled)

        return EncoderOutput(sequence=sequence, embedding=embedding)

    def config_dict(self) -> dict:
        return {"class": self.__class__.__name__, **asdict(self.config)}

    @classmethod
    def from_config_dict(cls, d: dict) -> "TemporalTransformerEncoder":
        cfg = {k: v for k, v in d.items() if k != "class"}
        return cls(EncoderConfig(**cfg))


# --------------------------------------------------------------------------- #
# GRU encoder (mask-safe, fixed embedding)
# --------------------------------------------------------------------------- #
@register_model
class GRUEncoder(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        config = EncoderConfig(**asdict(config))
        config.validate()
        self.config = config

        self.input_proj = nn.Linear(config.input_dim, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.gru = nn.GRU(
            input_size=config.d_model,
            hidden_size=config.d_model,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.embedding_proj = nn.Linear(config.d_model, config.embedding_dim)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _check_valid(self, valid_mask: torch.Tensor) -> None:
        if not valid_mask.any(dim=1).all():
            raise ValueError(
                "GRUEncoder.forward: batch contains one or more samples with zero "
                "valid tokens; mean pooling is undefined for an all-padding "
                "sequence. Drop all-padding samples before encoding."
            )

    def forward(
        self, features: torch.Tensor, valid_mask: torch.Tensor
    ) -> EncoderOutput:
        if features.dim() != 3:
            raise ValueError("features must be [B, L, F]")
        b, length, f = features.shape
        if f != self.config.input_dim:
            raise ValueError(
                f"features last dim {f} != configured input_dim "
                f"{self.config.input_dim}"
            )
        if length > self.config.max_length:
            raise ValueError(
                f"sequence length {length} exceeds max_length "
                f"{self.config.max_length}"
            )
        if valid_mask.shape != (b, length):
            raise ValueError("valid_mask must be [B, L]")

        self._check_valid(valid_mask)

        x = self.input_proj(features)
        x = self.dropout(x)

        # Mask-safe: zero padded positions so they neither carry signal nor
        # pollute the pooled representation.
        x = x * valid_mask.float().unsqueeze(-1)
        sequence, _ = self.gru(x)  # [B, L, d_model]

        mask_f = valid_mask.float().unsqueeze(-1)
        summed = (sequence * mask_f).sum(dim=1)
        counts = mask_f.sum(dim=1).clamp(min=1.0)
        pooled = summed / counts
        embedding = self.embedding_proj(pooled)

        return EncoderOutput(sequence=sequence, embedding=embedding)

    def config_dict(self) -> dict:
        return {"class": self.__class__.__name__, **asdict(self.config)}

    @classmethod
    def from_config_dict(cls, d: dict) -> "GRUEncoder":
        cfg = {k: v for k, v in d.items() if k != "class"}
        return cls(EncoderConfig(**cfg))


# --------------------------------------------------------------------------- #
# MLP autoencoder (standalone; flattened fixed-length input)
# --------------------------------------------------------------------------- #
@register_model
class MLPAutoencoder(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        config = EncoderConfig(**asdict(config))
        config.validate()
        self.config = config
        self.max_length = config.max_length
        self.input_dim = config.input_dim

        # Per-timestep input augmented with a validity channel.
        in_features = self.max_length * (self.input_dim + 1)
        out_features = self.max_length * self.input_dim
        hidden = config.dim_feedforward

        self.encoder = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden, config.embedding_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(config.embedding_dim, hidden),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden, out_features),
        )

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _check_valid(self, valid_mask: torch.Tensor) -> None:
        if not valid_mask.any(dim=1).all():
            raise ValueError(
                "MLPAutoencoder.forward: batch contains one or more samples with "
                "zero valid tokens; reconstruction over an all-padding window is "
                "undefined. Drop all-padding samples before encoding."
            )

    def forward(
        self, features: torch.Tensor, valid_mask: torch.Tensor
    ) -> EncoderOutput:
        if features.dim() != 3:
            raise ValueError("features must be [B, L, F]")
        b, length, f = features.shape
        if f != self.input_dim:
            raise ValueError(
                f"features last dim {f} != configured input_dim {self.input_dim}"
            )
        if length > self.max_length:
            raise ValueError(
                f"sequence length {length} exceeds max_length {self.max_length}"
            )
        if valid_mask.shape != (b, length):
            raise ValueError("valid_mask must be [B, L]")

        self._check_valid(valid_mask)

        if length < self.max_length:
            pad_feat = torch.zeros(
                b, self.max_length - length, f, device=features.device
            )
            pad_mask = torch.zeros(
                b, self.max_length - length, dtype=torch.bool, device=features.device
            )
            feat = torch.cat([features, pad_feat], dim=1)
            vm = torch.cat([valid_mask, pad_mask], dim=1)
        else:
            feat, vm = features, valid_mask

        feat_z = feat * vm.float().unsqueeze(-1)
        mask_ch = vm.float().unsqueeze(-1)
        flat = torch.cat([feat_z, mask_ch], dim=-1).flatten(1)
        embedding = self.encoder(flat)
        recon = self.decoder(embedding).view(b, self.max_length, self.input_dim)
        # Per-timestep reconstruction for the original window length.
        sequence = recon[:, :length, :]
        return EncoderOutput(sequence=sequence, embedding=embedding)

    def config_dict(self) -> dict:
        return {"class": self.__class__.__name__, **asdict(self.config)}

    @classmethod
    def from_config_dict(cls, d: dict) -> "MLPAutoencoder":
        cfg = {k: v for k, v in d.items() if k != "class"}
        return cls(EncoderConfig(**cfg))


# --------------------------------------------------------------------------- #
# Self-supervised wrapper: temporal encoder + heads
# --------------------------------------------------------------------------- #
class SelfSupervisedModel(nn.Module):
    """Wraps a temporal encoder and SSL prediction heads.

    The wrapped encoder must emit a ``sequence`` tensor of width ``d_model``
    (i.e. :class:`TemporalTransformerEncoder` or :class:`GRUEncoder`). The heads
    produce per-timestep sensor/action reconstructions, next-step sensor/action
    predictions, and a whole-sequence temporal-order logit.

    ``forward`` returns a dict of *predictions only* (no metadata):

        - ``sensor_reconstruction`` : [B, L, n_sensors]
        - ``action_reconstruction`` : [B, L, n_actions]
        - ``next_sensor``          : [B, L, n_sensors]  (predicts t+1 from t)
        - ``next_action``          : [B, L, n_actions]  (predicts t+1 from t)
        - ``temporal_order_logits``: [B, 2]
    """

    def __init__(
        self,
        encoder: nn.Module,
        sensor_indices: Sequence[int],
        action_indices: Sequence[int],
    ):
        super().__init__()
        self.encoder = encoder
        self.sensor_indices = list(int(i) for i in sensor_indices)
        self.action_indices = list(int(i) for i in action_indices)
        self.n_sensors = len(self.sensor_indices)
        self.n_actions = len(self.action_indices)

        # d_model is taken from the encoder's configured width.
        d_model = getattr(encoder.config, "d_model", None)
        if d_model is None:
            raise ValueError(
                "SelfSupervisedModel requires an encoder exposing config.d_model"
            )
        embedding_dim = getattr(encoder.config, "embedding_dim", None)
        if embedding_dim is None:
            raise ValueError(
                "SelfSupervisedModel requires an encoder exposing config.embedding_dim"
            )

        self.sensor_head = nn.Linear(d_model, self.n_sensors)
        self.action_head = nn.Linear(d_model, self.n_actions)
        self.next_sensor_head = nn.Linear(d_model, self.n_sensors)
        self.next_action_head = nn.Linear(d_model, self.n_actions)
        self.order_head = nn.Linear(embedding_dim, 2)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, features: torch.Tensor, valid_mask: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        enc = self.encoder(features, valid_mask)
        seq = enc.sequence  # [B, L, d_model]
        emb = enc.embedding  # [B, embedding_dim]
        return PredictionOutput(emb, seq, **{
            "sensor_reconstruction": self.sensor_head(seq),
            "action_reconstruction": self.action_head(seq),
            "next_sensor": self.next_sensor_head(seq),
            "next_action": self.next_action_head(seq),
            "temporal_order_logits": self.order_head(emb),
        })

    def config_dict(self) -> dict:
        return {
            "class": self.__class__.__name__,
            "encoder_class": self.encoder.__class__.__name__,
            "encoder_config": self.encoder.config_dict(),
            "sensor_indices": self.sensor_indices,
            "action_indices": self.action_indices,
        }

    @classmethod
    def from_config_dict(cls, d: dict) -> "SelfSupervisedModel":
        enc_cls = MODEL_REGISTRY[d["encoder_class"]]
        encoder = enc_cls.from_config_dict(d["encoder_config"])
        return cls(
            encoder=encoder,
            sensor_indices=d["sensor_indices"],
            action_indices=d["action_indices"],
        )
