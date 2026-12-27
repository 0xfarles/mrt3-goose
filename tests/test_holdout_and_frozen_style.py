"""Unit tests for explicit holdout manifests and frozen-style training sampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mrt3_goose.config import TrainDataConfig
from mrt3_goose.tokenize.sharder import TokenShard
from mrt3_goose.train.dataset import (
    LoadedShard,
    ShardBatchSampler,
    load_holdout_manifest,
    split_shards_by_track,
)


def _dummy_loaded_shard(track_id: str, slice_idx: int = 1, n_frames: int = 1200) -> LoadedShard:
    rng = np.random.default_rng(abs(hash((track_id, slice_idx))) % (2**32))
    n_style = max(6, n_frames // 125)
    # Give every style window a distinct unique integer value so we can verify exact selection
    style_tokens = np.repeat(np.arange(1, n_style + 1, dtype=np.int32)[:, None], 12, axis=1)
    guitar = rng.integers(0, 1024, size=(n_frames, 8), dtype=np.int32)
    target = rng.integers(0, 1024, size=(n_frames, 12), dtype=np.int32)
    shard = TokenShard(
        slice_id=f"{track_id}__s{slice_idx:03d}",
        guitar_tokens=guitar,
        role_tokens={"bass+drums+other": target, "other": target},
        style_tokens=style_tokens,
        style_hop_frames=125,
        lookahead_frames=8,
        metadata={"track_id": track_id, "energy_state": "groove"},
    )
    return LoadedShard(
        shard=shard,
        shard_path=Path(f"/tmp/{shard.slice_id}.npz"),
        slice_id=shard.slice_id,
        track_id=track_id,
        energy_state="groove",
        aligned_frames=n_frames - 8,
        available_roles=("bass+drums+other", "other"),
    )


def test_frozen_style_prob_broadcasts_constant_disjoint_window() -> None:
    sh = _dummy_loaded_shard("raw_flac_stagea__2023_test_track", n_frames=1500)
    cfg = TrainDataConfig(
        window_frames=250,
        roles=("bass+drums+other",),
        style_mask_prob=0.0,
        guitar_mask_prob=0.0,
        role_mask_prob=0.0,
        style_suffix_prob_k4=0.0,
        style_suffix_prob_k6=0.0,
        style_suffix_prob_k12=1.0,
        frozen_style_prob=1.0,
    )
    sampler = ShardBatchSampler([sh], cfg)
    batch = sampler.sample_batch(np.random.default_rng(0), batch_size=4)
    # Encoder channels 0..11 are the 12 MusicCoCa style tokens
    for b in range(4):
        style_seq = batch.source_tokens[b, :, :12]
        # Constant across ALL 250 frames (matches live Hello A2A frozen 10s prompt!)
        assert np.all(style_seq == style_seq[0:1, :]), "Expected constant frozen style across crop"


def test_holdout_manifest_splits_deterministically_with_missing_allowed(tmp_path: Path) -> None:
    manifest_path = tmp_path / "holdouts.yaml"
    manifest_path.write_text(
        "legacy_2022_val:\n"
        "  - track_legacy\n"
        "holdout_a_unseen_titles:\n"
        "  - track_ha_present\n"
        "  - track_ha_filtered_out\n"
        "holdout_b_seen_titles_unseen_dates:\n"
        "  - track_hb_present\n",
        encoding="utf-8",
    )
    hm = load_holdout_manifest(manifest_path)
    assert set(hm["all"]) == {
        "track_legacy",
        "track_ha_present",
        "track_ha_filtered_out",
        "track_hb_present",
    }

    shards = [
        _dummy_loaded_shard("track_train_1"),
        _dummy_loaded_shard("track_train_2"),
        _dummy_loaded_shard("track_legacy"),
        _dummy_loaded_shard("track_ha_present"),
        _dummy_loaded_shard("track_hb_present"),
    ]
    tr, va = split_shards_by_track(
        shards,
        explicit_val_tracks=hm["all"],
        allow_missing_explicit_val=True,
    )
    assert {s.track_id for s in tr} == {"track_train_1", "track_train_2"}
    assert {s.track_id for s in va} == {"track_legacy", "track_ha_present", "track_hb_present"}
