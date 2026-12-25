"""Episode-level train/validation split for OpenLET VLA datasets.

The dataset stores all episodes in a few physical files, and LeRobot's
`episodes=` subsetting has subtle index/delta-timestamp interactions in the
version vendored here.  Splitting by *absolute frame index* on top of the
already-built full dataset is safer:

* every episode is assigned entirely to train or val, never both;
* action chunks / future frames cannot cross the split boundary because a
  validation episode's whole frame range is held out;
* the underlying LeRobotDataset is still instantiated once with
  ``episodes=None``, so its internal absolute indexing stays valid.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

from torch.utils.data import Dataset, Subset


EpisodeKey = Tuple[str, int]
Entry = Tuple[EpisodeKey, int, int]  # (group/data_name, episode_index), from, to


def _episode_records(sub_dataset: Dataset) -> Iterable[Tuple[int, int, int]]:
    """Yield (episode_index, dataset_from_index, dataset_to_index)."""
    meta = sub_dataset.dataset.meta
    episodes = meta.episodes
    episode_indices = episodes["episode_index"]
    from_indices = episodes["dataset_from_index"]
    to_indices = episodes["dataset_to_index"]
    for i in range(len(episodes)):
        yield int(episode_indices[i]), int(from_indices[i]), int(to_indices[i])


def _iter_entries(dataset: Dataset) -> Iterable[Entry]:
    """Yield (episode_key, global_from, global_to) for single/multi VLA datasets."""
    if hasattr(dataset, "_datasets") and hasattr(dataset, "dataset_start_index"):
        # MultiVLADataset: concatenation of one or more VLADataset instances.
        for sub_idx, sub_dataset in enumerate(dataset._datasets):
            offset = int(dataset.dataset_start_index[sub_idx])
            data_name = str(getattr(sub_dataset, "data_name", f"dataset_{sub_idx}"))
            for ep_idx, ep_from, ep_to in _episode_records(sub_dataset):
                yield (data_name, ep_idx), offset + ep_from, offset + ep_to
    else:
        data_name = str(getattr(dataset, "data_name", "default"))
        for ep_idx, ep_from, ep_to in _episode_records(dataset):
            yield (data_name, ep_idx), ep_from, ep_to


def choose_val_episodes(
    entries: Sequence[Entry],
    val_ratio: float,
    seed: int,
) -> Tuple[set[EpisodeKey], Dict[str, List[int]]]:
    """Deterministically choose validation episodes, grouped by data_name."""
    keys_by_group: Dict[str, set[int]] = defaultdict(set)
    for (data_name, ep_idx), _ep_from, _ep_to in entries:
        keys_by_group[data_name].add(ep_idx)

    val_keys: set[EpisodeKey] = set()
    manifest_episodes: Dict[str, List[int]] = {}
    rng = random.Random(seed)

    for data_name in sorted(keys_by_group):
        episode_ids = sorted(keys_by_group[data_name])
        n_total = len(episode_ids)
        if n_total <= 1:
            # Never split a one-episode dataset: it would leave no training data.
            n_val = 0
        else:
            n_val = int(round(n_total * float(val_ratio)))
            if val_ratio > 0 and n_val == 0:
                n_val = 1
            n_val = min(n_val, n_total - 1)
        chosen = sorted(rng.sample(episode_ids, n_val)) if n_val > 0 else []
        manifest_episodes[data_name] = chosen
        val_keys.update((data_name, ep_idx) for ep_idx in chosen)

    return val_keys, manifest_episodes


def build_episode_split(
    dataset: Dataset,
    val_ratio: float,
    seed: int = 42,
) -> Tuple[Subset, Subset, dict]:
    """Return (train_subset, val_subset, manifest) using episode-level split.

    ``val_ratio`` is a fraction in [0, 1).  0 disables the split entirely.
    """
    val_ratio = float(val_ratio)
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0, 1), got {val_ratio}")

    entries = list(_iter_entries(dataset))
    if not entries:
        raise ValueError("Cannot split an empty dataset")

    val_keys, manifest_episodes = choose_val_episodes(entries, val_ratio, seed)

    train_indices: List[int] = []
    val_indices: List[int] = []
    for key, ep_from, ep_to in entries:
        target = val_indices if key in val_keys else train_indices
        target.extend(range(ep_from, ep_to))

    if not train_indices:
        raise ValueError("Episode split produced an empty training set; lower val_ratio")
    if val_ratio > 0 and not val_indices:
        raise ValueError("Episode split produced an empty validation set")

    manifest = {
        "seed": int(seed),
        "val_ratio": val_ratio,
        "num_train_frames": len(train_indices),
        "num_val_frames": len(val_indices),
        "num_val_episodes": sum(len(v) for v in manifest_episodes.values()),
        "val_episodes": manifest_episodes,
    }
    train_subset = Subset(dataset, train_indices)
    val_subset = Subset(dataset, val_indices) if val_indices else None
    return train_subset, val_subset, manifest
