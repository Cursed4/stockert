"""Shard reader for training.

Reads one shard at a time (never the whole dataset), shuffles within the shard, and
builds the 91 input planes only for the current batch. The batch plan for an epoch is
deterministic from (seed, epoch), so a resumed run can skip ahead to where it stopped.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from hcb.encoding import records_to_planes

MAX_ELO = 2400.0
CLOCK_SCALE = np.log1p(7200.0)  # 2 hours maps to 1.0


def make_cond(own_elo, opp_elo, profile, clock) -> np.ndarray:
    """Conditioning vector, shape (N, 7). See hcb.model.COND_DIM."""
    own_elo = np.asarray(own_elo, dtype=np.float32)
    opp_elo = np.asarray(opp_elo, dtype=np.float32)
    profile = np.asarray(profile, dtype=np.float32)
    clock = np.asarray(clock, dtype=np.float32)
    missing = clock < 0
    clk = np.where(missing, 0.0, np.log1p(np.maximum(clock, 0.0)) / CLOCK_SCALE).astype(np.float32)
    cond = np.concatenate(
        [
            (own_elo / MAX_ELO)[:, None],
            (opp_elo / MAX_ELO)[:, None],
            profile,
            clk[:, None],
            missing.astype(np.float32)[:, None],
        ],
        axis=1,
    )
    return cond


def list_shards(split_dir: Path) -> list[Path]:
    return sorted(Path(split_dir).glob("*.npz"))


def _load(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _batch_from(arrays: dict, idx: np.ndarray):
    planes = records_to_planes(
        arrays["boards"][idx],
        arrays["castle"][idx],
        arrays["ep"][idx],
        arrays["rep"][idx],
        arrays["white"][idx],
    )
    cond = make_cond(
        arrays["own_elo"][idx], arrays["opp_elo"][idx], arrays["profile"][idx], arrays["clock"][idx]
    )
    return (
        torch.from_numpy(planes),
        torch.from_numpy(cond),
        torch.from_numpy(arrays["move"][idx].astype(np.int64)),
        torch.from_numpy(arrays["result"][idx].astype(np.float32)),
    )


def epoch_plan(shards: list[Path], batch_size: int, seed: int, epoch: int, shuffle: bool = True):
    """List of (shard_index, index array) for one epoch. Batches never cross shards;
    a shard's last partial batch is kept."""
    rng = np.random.default_rng(seed * 1_000_003 + epoch)
    order = rng.permutation(len(shards)) if shuffle else np.arange(len(shards))
    plan = []
    for si in order:
        with np.load(shards[si]) as z:
            n = len(z["move"])
        idx = rng.permutation(n) if shuffle else np.arange(n)
        for start in range(0, n, batch_size):
            plan.append((int(si), idx[start:start + batch_size]))
    return plan


def iter_epoch(shards: list[Path], batch_size: int, seed: int, epoch: int,
               start_batch: int = 0, shuffle: bool = True):
    """Yields (batch tuple, batch index within this epoch). Starts at start_batch."""
    plan = epoch_plan(shards, batch_size, seed, epoch, shuffle)
    cache_i, cache = None, None
    for b in range(start_batch, len(plan)):
        si, idx = plan[b]
        if si != cache_i:
            cache = _load(shards[si])
            cache_i = si
        yield _batch_from(cache, np.sort(idx)), b


def num_batches(shards: list[Path], batch_size: int, seed: int = 0, epoch: int = 0) -> int:
    return len(epoch_plan(shards, batch_size, seed, epoch, shuffle=False))
