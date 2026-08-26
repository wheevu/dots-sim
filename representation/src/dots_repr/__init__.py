"""dots_repr: PyTorch temporal models and self-supervised objectives.

Public API:
    models: encoders, configs, SelfSupervisedModel, resolve_feature_indices
    objectives: ObjectiveConfig, masking, losses, contrastive_status
    training: seed_everything, TrainingConfig, train_model, extract_embeddings
    checkpoints: save_checkpoint, load_checkpoint, reconstruct_model
    runs: create_immutable_run and atomic artifact writers
"""

from .models import (
    EncoderConfig,
    EncoderOutput,
    TemporalTransformerEncoder,
    GRUEncoder,
    MLPAutoencoder,
    SelfSupervisedModel,
    resolve_feature_indices,
)
from .objectives import (
    ObjectiveConfig,
    apply_masking,
    compute_masked_reconstruction_losses,
    compute_next_step_losses,
    make_temporal_order_batch,
    compute_temporal_order_loss,
    contrastive_status,
)
from .training import (
    seed_everything,
    TrainingConfig,
    train_model,
    extract_embeddings,
)
from .checkpoints import (
    save_checkpoint,
    load_checkpoint,
    reconstruct_model,
)
from . import runs
from .io import DatasetBundle, load_dataset
from .validation import ValidationReport, DatasetValidationError, validate_dataset
from .splits import build_split_manifest, save_split_manifest, load_split_manifest, build_generation_holdout_manifest
from .normalization import Normalizer, movement_deltas
from .data import TrajectoryWindowDataset, collate_windows
from .schema import SCHEMA_VERSION, PRIMARY_FEATURE_COLUMNS, SENSOR_COLUMNS, ACTION_COLUMNS, EVENT_COLUMNS, GENOME_COLUMNS

__all__ = [
    "EncoderConfig",
    "EncoderOutput",
    "TemporalTransformerEncoder",
    "GRUEncoder",
    "MLPAutoencoder",
    "SelfSupervisedModel",
    "resolve_feature_indices",
    "ObjectiveConfig",
    "apply_masking",
    "compute_masked_reconstruction_losses",
    "compute_next_step_losses",
    "make_temporal_order_batch",
    "compute_temporal_order_loss",
    "contrastive_status",
    "seed_everything",
    "TrainingConfig",
    "train_model",
    "extract_embeddings",
    "save_checkpoint",
    "load_checkpoint",
    "reconstruct_model",
    "runs",
    "DatasetBundle", "load_dataset", "ValidationReport", "DatasetValidationError",
    "validate_dataset", "build_split_manifest", "save_split_manifest",
    "load_split_manifest", "build_generation_holdout_manifest", "Normalizer",
    "movement_deltas", "TrajectoryWindowDataset", "collate_windows",
    "SCHEMA_VERSION", "PRIMARY_FEATURE_COLUMNS", "SENSOR_COLUMNS", "ACTION_COLUMNS", "EVENT_COLUMNS", "GENOME_COLUMNS",
]
