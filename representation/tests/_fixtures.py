"""In-memory test fixtures: a local schema and tiny batch builders.

These intentionally do NOT rely on the sibling data layer. They mirror the
documented feature ordering (8 sensors, 6 actions, energy, movement deltas,
8 event deltas, signal_emitted) so the model/schema contract is exercised
end-to-end without editing data-layer files.
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset, DataLoader

SENSOR_NAMES = [
    "food_angle_sin",
    "food_angle_cos",
    "food_dist",
    "other_angle_sin",
    "other_angle_cos",
    "wall_dist",
    "energy",
    "neighbor_signal",
]
ACTION_NAMES = [
    "turn_left",
    "turn_right",
    "accelerate",
    "eat",
    "attack",
    "broadcast",
]
EXTRA_NAMES = [
    "energy_self",
    "move_dx",
    "move_dy",
    "move_dheading",
    "move_dspeed",
    "event_0",
    "event_1",
    "event_2",
    "event_3",
    "event_4",
    "event_5",
    "event_6",
    "event_7",
    "signal_emitted",
]

PRIMARY_FEATURE_COLUMNS = SENSOR_NAMES + ACTION_NAMES + EXTRA_NAMES
INPUT_DIM = len(PRIMARY_FEATURE_COLUMNS)  # 28

SENSOR_INDICES = list(range(8))
ACTION_INDICES = list(range(8, 14))


def make_tensor_batch(
    b: int,
    length: int,
    input_dim: int = INPUT_DIM,
    valid_lengths=None,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    """Build an in-memory batch dict.

    ``valid_lengths`` (optional) is a list of per-sample valid token counts in
    ``[1, length]``. If omitted, all tokens are valid.
    """
    g = torch.Generator().manual_seed(seed)
    features = torch.randn(b, length, input_dim, generator=g, device=device)
    if valid_lengths is None:
        valid_lengths = [length] * b
    valid_mask = torch.zeros(b, length, dtype=torch.bool, device=device)
    for i, vl in enumerate(valid_lengths):
        vl = max(1, min(length, vl))
        valid_mask[i, :vl] = True
    return {
        "features": features,
        "valid_mask": valid_mask,
        "metadata": [{"sample_id": i} for i in range(b)],
    }


class BatchDataset(Dataset):
    def __init__(self, n: int, length: int, input_dim: int = INPUT_DIM, seed: int = 0):
        self.items = [make_tensor_batch(1, length, input_dim, seed=seed + i) for i in range(n)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def make_loader(n: int, length: int, batch_size: int = 4, seed: int = 0):
    ds = BatchDataset(n, length, seed=seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=False)
