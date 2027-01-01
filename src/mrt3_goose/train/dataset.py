"""Sharded `.npz` dataset loader & balanced batch sampler for MRT3 A2A LoRA training.

Enforces AGENTS.md invariants:
- Consumes offline pre-tokenized `.npz` shards (zero audio codecs in training loop).
- Strict 8-frame (320 ms) look-ahead alignment via `align_input_and_target`.
- Deterministic track-level train/val splitting (never splits slices or pitch-shifted
  transpositions of the same song across train and validation).
- Energy-state balanced sampling (`40% groove / 30% build / 15% quiet / 15% peak`).
- Live-knob CFG guidance sampling across normal operating ranges plus MusicCoCa suffix
  masking (`k = 6` matching Hello A2A's `style_rvq_levels = 6`, `k = 12`, and random `k`).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from mrt3_goose.config import TrainDataConfig
from mrt3_goose.tokenize.alignment import (
    ENCODER_NUM_CHANNELS,
    FRAME_RATE_HZ,
    INPUT_RVQ_LEVELS,
    MASK_TOKEN_RAW,
    STYLE_RVQ_LEVELS,
    TARGET_RVQ_LEVELS,
    align_input_and_target,
    encode_target_unique_tokens,
    expand_style_windows_to_frames,
    pack_encoder_inputs,
    sample_training_guidance,
)
from mrt3_goose.tokenize.sharder import TokenShard, load_token_shard

logger = logging.getLogger(__name__)

_PITCH_SUFFIX_RE = re.compile(r"__p[+-]\d+(?:d\d+)?$")
_SLICE_SUFFIX_RE = re.compile(r"__s\d+$")
# SpectroStream q0 codebook index for silence (magenta_rt/config.py:SILENT_SPECTROSTREAM_TOKENS)
SILENT_SPECTROSTREAM_Q0_TOKEN: int = 681
_KEYS_ROLES: frozenset[str] = frozenset({"other", "bass+other", "drums+other", "bass+drums+other"})
_RHYTHM_SOLO_ROLES: frozenset[str] = frozenset({"bass", "drums"})


@dataclass(frozen=True)
class LoadedShard:
    """One pre-tokenized `.npz` shard loaded into RAM with canonical split/sampling metadata."""

    shard: TokenShard
    shard_path: Path
    slice_id: str
    track_id: str
    energy_state: str
    aligned_frames: int
    available_roles: tuple[str, ...]

    @property
    def aligned_duration_sec(self) -> float:
        return self.aligned_frames / float(FRAME_RATE_HZ)


@dataclass(frozen=True)
class TrainingBatch:
    """Collated parallel teacher-forcing batch ready for `teacher_forced_forward`."""

    source_tokens: np.ndarray  # (B, T, 24) int32
    target_unique_tokens: np.ndarray  # (B, T, 12) int32
    valid_mask: np.ndarray  # (B, T) bool
    slice_ids: tuple[str, ...]
    roles: tuple[str, ...]


def is_pitch_shifted_shard(slice_id: str) -> bool:
    """Return True if `slice_id` carries a pitch-shift suffix (`__p+1`, `__p-2`, etc.)."""
    return _PITCH_SUFFIX_RE.search(slice_id.strip()) is not None


def canonical_track_id(slice_id: str, metadata_track_id: str | None = None) -> str:
    """Resolve canonical song-level `track_id` stripping slice (`__sNNN`) and pitch (`__p±N`) tags.

    Guarantees that multiple slices and ±1/±2 semitone pitch-shifted copies of the same
    track ALWAYS share one `track_id` and never leak across train/val splits.
    """
    base = (metadata_track_id or "").strip()
    if base:
        base = _PITCH_SUFFIX_RE.sub("", base)
        return base
    cleaned = _PITCH_SUFFIX_RE.sub("", slice_id.strip())
    cleaned = _SLICE_SUFFIX_RE.sub("", cleaned)
    return cleaned or slice_id


def discover_shard_paths(inputs: Sequence[Path]) -> list[Path]:
    """Discover `.npz` token shard files deterministically from files or directories."""
    paths: list[Path] = []
    seen: set[Path] = set()
    for raw in inputs:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"Shard path does not exist: {path}")
        if path.is_file():
            if path.suffix.lower() != ".npz":
                raise ValueError(f"Expected .npz token shard, got {path}")
            rp = path.resolve()
            if rp not in seen:
                seen.add(rp)
                paths.append(path)
        elif path.is_dir():
            for cand in sorted(path.rglob("*.npz")):
                if cand.name.startswith("."):
                    continue
                rp = cand.resolve()
                if rp not in seen:
                    seen.add(rp)
                    paths.append(cand)
    return paths


def load_shards(
    shard_inputs: Sequence[Path],
    *,
    trim_edge_frames: int = 0,
    allowed_roles: Sequence[str] | None = None,
    respect_excluded_roles: bool = True,
) -> list[LoadedShard]:
    """Load pre-tokenized `.npz` shards into RAM and validate frame alignment & roles."""
    shard_paths = discover_shard_paths(shard_inputs)
    if not shard_paths:
        raise FileNotFoundError(f"No .npz token shards found under {list(shard_inputs)}")

    allowed_set = set(allowed_roles) if allowed_roles is not None else None
    loaded: list[LoadedShard] = []
    for sp in shard_paths:
        shard = load_token_shard(sp)
        num_frames = int(shard.guitar_tokens.shape[0])
        aligned_frames = num_frames - 2 * trim_edge_frames - shard.lookahead_frames
        if aligned_frames <= 0:
            raise ValueError(
                f"Shard '{shard.slice_id}' ({sp}) has {num_frames} frames, too short for "
                f"trim_edge_frames={trim_edge_frames} and "
                f"lookahead_frames={shard.lookahead_frames}."
            )

        meta = shard.metadata
        excluded_set: set[str] = set()
        if respect_excluded_roles:
            raw_excl = meta.get("excluded_roles") or ()
            if isinstance(raw_excl, str):
                raw_excl = [r.strip() for r in raw_excl.split(",") if r.strip()]
            # Full-band accompaniment sums all three stems so rhythm->other bleed is harmless there
            excluded_set = {str(r) for r in raw_excl if str(r) != "bass+drums+other"}

        avail_roles = tuple(
            r
            for r in shard.role_tokens
            if (allowed_set is None or r in allowed_set) and r not in excluded_set
        )
        if not avail_roles:
            raise ValueError(
                f"Shard '{shard.slice_id}' ({sp}) has none of the requested roles "
                f"{sorted(allowed_set or [])} after excluding {sorted(excluded_set)}; "
                f"available: {sorted(shard.role_tokens.keys())}"
            )

        track_id = canonical_track_id(
            shard.slice_id,
            str(meta["track_id"]) if meta.get("track_id") else None,
        )
        energy_state = str(meta.get("energy_state", "unknown")).strip().lower() or "unknown"
        loaded.append(
            LoadedShard(
                shard=shard,
                shard_path=sp,
                slice_id=shard.slice_id,
                track_id=track_id,
                energy_state=energy_state,
                aligned_frames=aligned_frames,
                available_roles=avail_roles,
            )
        )
    return loaded


def load_holdout_manifest(path: Path) -> dict[str, tuple[str, ...]]:
    """Load explicit holdout track lists from a YAML manifest.

    Supports keys: `legacy_2022_val`, `holdout_a_unseen_titles`,
    `holdout_b_seen_titles_unseen_dates`, and/or `explicit_val_tracks`.
    Returns canonicalized track IDs grouped by bucket plus a deduplicated `all` tuple.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in holdout manifest {path}.")

    def _norm_list(key: str) -> tuple[str, ...]:
        vals = raw.get(key) or []
        return tuple(canonical_track_id(str(v), str(v)) for v in vals if str(v).strip())

    legacy = _norm_list("legacy_2022_val")
    ha = _norm_list("holdout_a_unseen_titles")
    hb = _norm_list("holdout_b_seen_titles_unseen_dates")
    extra = _norm_list("explicit_val_tracks")
    merged = tuple(dict.fromkeys((*legacy, *ha, *hb, *extra)))
    if not merged:
        raise ValueError(f"Holdout manifest {path} contains 0 validation track IDs.")
    return {
        "all": merged,
        "legacy_2022_val": legacy,
        "holdout_a_unseen_titles": ha,
        "holdout_b_seen_titles_unseen_dates": hb,
    }


def split_shards_by_track(
    shards: Sequence[LoadedShard],
    *,
    val_fraction: float = 0.15,
    seed: int = 42,
    explicit_val_tracks: Sequence[str] = (),
    allow_missing_explicit_val: bool = False,
) -> tuple[list[LoadedShard], list[LoadedShard]]:
    """Deterministically split shards into `(train, val)` strictly grouped by `track_id`.

    Never splits slices or pitch-shifted variants of the same song across train and val.
    If `val_fraction == 0.0` or only 1 unique track is present (e.g. Gate 3 overfit),
    returns `(list(shards), [])`.
    """
    if not shards:
        raise ValueError("Cannot split an empty shard list.")

    unique_tracks = sorted({s.track_id for s in shards})

    if explicit_val_tracks:
        val_set = {canonical_track_id(t, t) for t in explicit_val_tracks}
        missing = val_set - set(unique_tracks)
        if missing and not allow_missing_explicit_val:
            raise KeyError(
                f"explicit_val_tracks not found in shards: {sorted(missing)}. "
                f"Available tracks: {unique_tracks}"
            )
        if missing:
            logger.warning(
                "Holdout manifest tracks not present in loaded shards (%d missing, %d matched): %s",
                len(missing),
                len(val_set & set(unique_tracks)),
                sorted(missing),
            )
        present_val = val_set & set(unique_tracks)
        if not present_val:
            raise KeyError(
                f"None of explicit_val_tracks matched available shards ({len(unique_tracks)})."
            )
        train_shards = [s for s in shards if s.track_id not in present_val]
        val_shards = [s for s in shards if s.track_id in present_val]
        if not train_shards:
            raise ValueError("explicit_val_tracks selected all tracks; train split is empty.")
    elif val_fraction <= 0.0 or len(unique_tracks) < 2:
        return list(shards), []
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(unique_tracks))
        n_val = max(1, min(len(unique_tracks) - 1, int(round(len(unique_tracks) * val_fraction))))
        val_set = {unique_tracks[int(i)] for i in perm[:n_val]}
        train_shards = [s for s in shards if s.track_id not in val_set]
        val_shards = [s for s in shards if s.track_id in val_set]

    train_tracks = {s.track_id for s in train_shards}
    val_tracks = {s.track_id for s in val_shards}
    assert train_tracks.isdisjoint(val_tracks), (
        f"Track leakage detected between train and val splits: {train_tracks & val_tracks}"
    )
    return train_shards, val_shards


def compute_energy_sampling_weights(
    shards: Sequence[LoadedShard],
    energy_weights: Mapping[str, float],
) -> np.ndarray:
    """Compute per-shard sampling probabilities balancing energy states per AGENTS.md Section 4.

    - Canonical states present in `shards` receive their configured target probability mass
      (re-normalized across present states when a subset like Gate 3 lacks some states).
    - Within each energy state bucket, shards are weighted proportionally to `aligned_frames`.
    - Any shards whose state is not configured with positive weight receive fallback mass
      proportional to their fraction of total aligned frames so no shard is silently starved.
    """
    if not shards:
        raise ValueError("Cannot compute sampling weights on an empty shard list.")

    by_state: dict[str, list[int]] = {}
    for idx, s in enumerate(shards):
        by_state.setdefault(s.energy_state, []).append(idx)

    total_frames = float(sum(s.aligned_frames for s in shards))
    assert total_frames > 0.0

    configured_states = [
        st for st in by_state if float(energy_weights.get(st, 0.0)) > 0.0
    ]
    unconfigured_states = [st for st in by_state if st not in configured_states]

    state_probs: dict[str, float] = {}
    if not configured_states:
        # Fallback: weight every state proportionally to its total aligned frames
        for st, idxs in by_state.items():
            state_probs[st] = sum(shards[i].aligned_frames for i in idxs) / total_frames
    else:
        unconf_frames = sum(
            shards[i].aligned_frames for st in unconfigured_states for i in by_state[st]
        )
        unconf_mass = unconf_frames / total_frames
        conf_mass = 1.0 - unconf_mass
        raw_conf_sum = sum(float(energy_weights[st]) for st in configured_states)
        for st in configured_states:
            state_probs[st] = conf_mass * (float(energy_weights[st]) / raw_conf_sum)
        for st in unconfigured_states:
            st_frames = sum(shards[i].aligned_frames for i in by_state[st])
            state_probs[st] = st_frames / total_frames

    weights = np.zeros((len(shards),), dtype=np.float64)
    for st, idxs in by_state.items():
        st_prob = state_probs[st]
        st_frames = float(sum(shards[i].aligned_frames for i in idxs))
        for i in idxs:
            weights[i] = st_prob * (shards[i].aligned_frames / st_frames)

    weights = weights / np.sum(weights)
    assert weights.shape == (len(shards),)
    assert bool(np.all(weights > 0.0)), f"Zero/negative shard weight produced: {weights}"
    assert abs(float(np.sum(weights)) - 1.0) < 1e-9
    return weights


def apply_style_suffix_mask(
    style_frames: np.ndarray,
    rng: np.random.Generator,
    *,
    prob_k4: float = 0.0,
    prob_k6: float = 0.50,
    prob_k12: float = 0.35,
) -> tuple[np.ndarray, int]:
    """Randomly mask trailing MusicCoCa RVQ levels to match Hello A2A (`k=4`, `k=6`) & full `k=12`.

    Returns `(masked_style_frames, active_levels_k)`.
    """
    assert style_frames.ndim == 2 and style_frames.shape[1] == STYLE_RVQ_LEVELS, (
        f"Expected style_frames shape (T, {STYLE_RVQ_LEVELS}), got {style_frames.shape}"
    )
    out = np.array(style_frames, dtype=np.int32, copy=True)
    u = float(rng.random())
    if u < prob_k4:
        k = 4
    elif u < prob_k4 + prob_k6:
        k = 6
    elif u < prob_k4 + prob_k6 + prob_k12:
        k = STYLE_RVQ_LEVELS
    else:
        k = int(rng.integers(1, STYLE_RVQ_LEVELS))

    if k < STYLE_RVQ_LEVELS:
        out[:, k:] = MASK_TOKEN_RAW
    return out, k


def _crop_and_pad_window(
    loaded: LoadedShard,
    *,
    role: str,
    window_frames: int,
    trim_edge_frames: int,
    start_frame: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract an 8-frame-aligned `(guitar, target_raw, style_frames, valid_mask)` crop."""
    shard = loaded.shard
    guitar_al, target_al = align_input_and_target(
        shard.guitar_tokens,
        shard.role_tokens[role],
        lookahead_frames=shard.lookahead_frames,
        trim_edge_frames=trim_edge_frames,
    )
    t_avail = int(guitar_al.shape[0])
    assert t_avail == loaded.aligned_frames

    if t_avail >= window_frames:
        assert 0 <= start_frame <= t_avail - window_frames, (
            f"start_frame={start_frame} out of [0, {t_avail - window_frames}]"
        )
        g_win = guitar_al[start_frame : start_frame + window_frames]
        t_win = target_al[start_frame : start_frame + window_frames]
        s_win = expand_style_windows_to_frames(
            shard.style_tokens,
            num_frames=window_frames,
            style_hop_frames=shard.style_hop_frames,
            frame_offset=trim_edge_frames + start_frame,
        )
        valid = np.ones((window_frames,), dtype=np.bool_)
        return g_win, t_win, s_win, valid

    # Short shard (< window_frames): right-pad with valid dummy tokens and valid_mask=False
    g_pad = np.full((window_frames, INPUT_RVQ_LEVELS), MASK_TOKEN_RAW, dtype=np.int32)
    t_pad = np.zeros((window_frames, TARGET_RVQ_LEVELS), dtype=np.int32)
    s_pad = np.full((window_frames, STYLE_RVQ_LEVELS), MASK_TOKEN_RAW, dtype=np.int32)
    valid = np.zeros((window_frames,), dtype=np.bool_)

    g_pad[:t_avail] = guitar_al
    t_pad[:t_avail] = target_al
    s_pad[:t_avail] = expand_style_windows_to_frames(
        shard.style_tokens,
        num_frames=t_avail,
        style_hop_frames=shard.style_hop_frames,
        frame_offset=trim_edge_frames,
    )
    valid[:t_avail] = True
    return g_pad, t_pad, s_pad, valid


class ShardBatchSampler:
    """Energy-balanced, role-diverse, live-knob training batch sampler over in-RAM shards."""

    def __init__(self, shards: Sequence[LoadedShard], cfg: TrainDataConfig) -> None:
        if not shards:
            raise ValueError("ShardBatchSampler requires at least one LoadedShard.")
        self.shards: tuple[LoadedShard, ...] = tuple(shards)
        self.cfg = cfg
        probs = compute_energy_sampling_weights(self.shards, cfg.energy_weights)
        if cfg.max_shifted_prob is not None:
            shifted_mask = np.array(
                [is_pitch_shifted_shard(s.slice_id) for s in self.shards], dtype=np.bool_
            )
            orig_mask = ~shifted_mask
            shifted_mass = float(np.sum(probs[shifted_mask]))
            orig_mass = float(np.sum(probs[orig_mask]))
            if shifted_mass > cfg.max_shifted_prob and orig_mass > 0.0:
                target_shifted = float(cfg.max_shifted_prob)
                target_orig = 1.0 - target_shifted
                scaled = np.zeros_like(probs)
                scaled[orig_mask] = probs[orig_mask] * (target_orig / orig_mass)
                if target_shifted > 0.0 and shifted_mass > 0.0:
                    scaled[shifted_mask] = probs[shifted_mask] * (target_shifted / shifted_mass)
                probs = scaled / float(np.sum(scaled))
        self.shard_probs = probs
        self._role_probs_per_shard: tuple[tuple[tuple[str, ...], np.ndarray], ...] = tuple(
            self._build_role_probs(s.available_roles) for s in self.shards
        )

    def _build_role_probs(
        self, available_roles: tuple[str, ...]
    ) -> tuple[tuple[str, ...], np.ndarray]:
        roles = tuple(r for r in self.cfg.roles if r in available_roles)
        assert roles, f"No configured roles present in shard roles {available_roles}."
        if self.cfg.role_weights is None:
            probs = np.full((len(roles),), 1.0 / len(roles), dtype=np.float64)
        else:
            raw = np.array(
                [float(self.cfg.role_weights.get(r, 0.0)) for r in roles], dtype=np.float64
            )
            if float(np.sum(raw)) <= 0.0:
                raw = np.ones((len(roles),), dtype=np.float64)
            probs = raw / np.sum(raw)
        return roles, probs

    def summarize_energy_distribution(self) -> dict[str, dict[str, float]]:
        """Return count, duration (sec), and effective sampling probability per energy state."""
        summary: dict[str, dict[str, float]] = {}
        for shard, prob in zip(self.shards, self.shard_probs, strict=True):
            entry = summary.setdefault(
                shard.energy_state,
                {"count": 0.0, "aligned_sec": 0.0, "sample_prob": 0.0},
            )
            entry["count"] += 1.0
            entry["aligned_sec"] += shard.aligned_duration_sec
            entry["sample_prob"] += float(prob)
        return summary

    def sample_batch(self, rng: np.random.Generator, batch_size: int) -> TrainingBatch:
        """Sample one collated batch `(B, T, 24)` / `(B, T, 12)` / `(B, T)`."""
        assert batch_size > 0, f"batch_size must be > 0, got {batch_size}"
        w = self.cfg.window_frames
        src_batch = np.empty((batch_size, w, ENCODER_NUM_CHANNELS), dtype=np.int32)
        tgt_batch = np.empty((batch_size, w, TARGET_RVQ_LEVELS), dtype=np.int32)
        mask_batch = np.empty((batch_size, w), dtype=np.bool_)
        slice_ids: list[str] = []
        roles_picked: list[str] = []

        shard_indices = rng.choice(
            len(self.shards), size=batch_size, replace=True, p=self.shard_probs
        )
        for b_idx, s_idx in enumerate(shard_indices):
            loaded = self.shards[int(s_idx)]
            roles, r_probs = self._role_probs_per_shard[int(s_idx)]
            role = str(roles[int(rng.choice(len(roles), p=r_probs))])

            max_start = max(0, loaded.aligned_frames - w)
            start_frame = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0

            g_win, t_win, s_win, valid = _crop_and_pad_window(
                loaded,
                role=role,
                window_frames=w,
                trim_edge_frames=self.cfg.trim_edge_frames,
                start_frame=start_frame,
            )

            # Guard against training keys-bearing roles (`other`, `bass+other`, `drums+other`,
            # `bass+drums+other`) on Peter-on-second-guitar stretches where `role_other` is
            # silent (q0 == 681). Retries up to 4 crops inside the shard; if the whole slice
            # has no keys, cleanly remaps to `bass+drums` (or `drums`/`bass`) so Trevor & Ben's
            # hottest guitar-led jams still train the rhythm section without teaching keys roles
            # to emit silence.
            valid_count = int(np.sum(valid))
            if valid_count > 0 and role in _KEYS_ROLES and "other" in loaded.shard.role_tokens:
                _, o_win, _, o_valid = _crop_and_pad_window(
                    loaded,
                    role="other",
                    window_frames=w,
                    trim_edge_frames=self.cfg.trim_edge_frames,
                    start_frame=start_frame,
                )
                sil_frac = float(
                    np.mean(o_win[: int(np.sum(o_valid)), 0] == SILENT_SPECTROSTREAM_Q0_TOKEN)
                )
                if sil_frac > 0.65 and max_start > 0:
                    best_start = start_frame
                    for _ in range(4):
                        cand_start = int(rng.integers(0, max_start + 1))
                        _, co_win, _, co_valid = _crop_and_pad_window(
                            loaded,
                            role="other",
                            window_frames=w,
                            trim_edge_frames=self.cfg.trim_edge_frames,
                            start_frame=cand_start,
                        )
                        c_sil = float(
                            np.mean(
                                co_win[: int(np.sum(co_valid)), 0]
                                == SILENT_SPECTROSTREAM_Q0_TOKEN
                            )
                        )
                        if c_sil < sil_frac:
                            sil_frac = c_sil
                            best_start = cand_start
                            if sil_frac <= 0.65:
                                break
                    if best_start != start_frame:
                        start_frame = best_start
                        g_win, t_win, s_win, valid = _crop_and_pad_window(
                            loaded,
                            role=role,
                            window_frames=w,
                            trim_edge_frames=self.cfg.trim_edge_frames,
                            start_frame=start_frame,
                        )
                if sil_frac > 0.65:
                    fallback = next(
                        (r for r in ("bass+drums", "drums", "bass") if r in roles),
                        None,
                    )
                    if fallback is not None:
                        role = fallback
                        g_win, t_win, s_win, valid = _crop_and_pad_window(
                            loaded,
                            role=role,
                            window_frames=w,
                            trim_edge_frames=self.cfg.trim_edge_frames,
                            start_frame=start_frame,
                        )
            elif valid_count > 0 and role in _RHYTHM_SOLO_ROLES:
                sil_frac = float(
                    np.mean(t_win[:valid_count, 0] == SILENT_SPECTROSTREAM_Q0_TOKEN)
                )
                if sil_frac > 0.65 and max_start > 0:
                    for _ in range(4):
                        cand_start = int(rng.integers(0, max_start + 1))
                        cg, ct, cs, cv = _crop_and_pad_window(
                            loaded,
                            role=role,
                            window_frames=w,
                            trim_edge_frames=self.cfg.trim_edge_frames,
                            start_frame=cand_start,
                        )
                        c_sil = float(
                            np.mean(ct[: int(np.sum(cv)), 0] == SILENT_SPECTROSTREAM_Q0_TOKEN)
                        )
                        if c_sil < sil_frac:
                            g_win, t_win, s_win, valid = cg, ct, cs, cv
                            sil_frac = c_sil
                            if sil_frac <= 0.65:
                                break
                if sil_frac > 0.65:
                    fallback = next(
                        (r for r in ("bass+drums", "bass+drums+other") if r in roles),
                        None,
                    )
                    if fallback is not None:
                        role = fallback
                        g_win, t_win, s_win, valid = _crop_and_pad_window(
                            loaded,
                            role=role,
                            window_frames=w,
                            trim_edge_frames=self.cfg.trim_edge_frames,
                            start_frame=start_frame,
                        )

            # Optional frozen-style mode: replace time-varying style tokens (which include up to
            # 10s of future accompaniment) with ONE constant style window sampled from a disjoint
            # position in the same shard, matching live Hello A2A's frozen 10-second prompt.
            if (
                self.cfg.frozen_style_prob > 0.0
                and float(rng.random()) < self.cfg.frozen_style_prob
            ):
                n_st = int(loaded.shard.style_tokens.shape[0])
                hop = max(1, int(loaded.shard.style_hop_frames))
                clip_frames = 10 * FRAME_RATE_HZ
                crop_start = int(self.cfg.trim_edge_frames) + int(start_frame)
                crop_end = crop_start + int(w)
                disjoint = [
                    k
                    for k in range(n_st)
                    if (k * hop + clip_frames <= crop_start) or (k * hop >= crop_end)
                ]
                if disjoint:
                    pick_k = int(disjoint[int(rng.integers(0, len(disjoint)))])
                else:
                    # Short slice: pick style window farthest in time from crop center
                    crop_mid = 0.5 * (crop_start + crop_end)
                    dists = [abs((k * hop + 0.5 * clip_frames) - crop_mid) for k in range(n_st)]
                    pick_k = int(np.argmax(dists))
                s_const = np.broadcast_to(
                    loaded.shard.style_tokens[pick_k][None, :], (w, STYLE_RVQ_LEVELS)
                ).copy()
                if valid_count < w:
                    s_const[valid_count:] = MASK_TOKEN_RAW
                s_win = s_const

            # Apply MusicCoCa suffix masking (k=4/k=6 Hello A2A / k=12 / random k)
            s_win_masked, _ = apply_style_suffix_mask(
                s_win,
                rng,
                prob_k4=self.cfg.style_suffix_prob_k4,
                prob_k6=self.cfg.style_suffix_prob_k6,
                prob_k12=self.cfg.style_suffix_prob_k12,
            )
            # Sample diverse live-knob CFG scales & modality dropout
            guidance = sample_training_guidance(
                rng,
                style_range=self.cfg.style_range,
                audio_range=self.cfg.audio_range,
                role_range=self.cfg.role_range,
                style_mask_prob=self.cfg.style_mask_prob,
                guitar_mask_prob=self.cfg.guitar_mask_prob,
                role_mask_prob=self.cfg.role_mask_prob,
            )

            src_batch[b_idx] = pack_encoder_inputs(
                style_tokens=s_win_masked,
                guitar_tokens=g_win,
                role_id=role,
                cfg_musiccoca=guidance.cfg_musiccoca,
                cfg_audio=guidance.cfg_audio,
                cfg_role=guidance.cfg_role,
                num_frames=w,
                mask_style=guidance.mask_style,
                mask_guitar=guidance.mask_guitar,
                mask_role=guidance.mask_role,
            )
            tgt_batch[b_idx] = encode_target_unique_tokens(t_win)
            mask_batch[b_idx] = valid
            slice_ids.append(loaded.slice_id)
            roles_picked.append(role)

        return TrainingBatch(
            source_tokens=src_batch,
            target_unique_tokens=tgt_batch,
            valid_mask=mask_batch,
            slice_ids=tuple(slice_ids),
            roles=tuple(roles_picked),
        )

    def sample_micro_batches(
        self,
        rng: np.random.Generator,
        *,
        micro_batch_size: int,
        grad_accum_steps: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample `K` micro-batches stacked along axis 0 for `jax.lax.scan` accumulation."""
        assert grad_accum_steps > 0
        srcs, tgts, masks = [], [], []
        for _ in range(grad_accum_steps):
            batch = self.sample_batch(rng, micro_batch_size)
            srcs.append(batch.source_tokens)
            tgts.append(batch.target_unique_tokens)
            masks.append(batch.valid_mask)
        return (
            np.stack(srcs, axis=0),
            np.stack(tgts, axis=0),
            np.stack(masks, axis=0),
        )


def build_deterministic_eval_batches(
    val_shards: Sequence[LoadedShard],
    cfg: TrainDataConfig,
    *,
    batch_size: int,
    num_batches: int | None = None,
    style_rvq_levels: int = 4,
    cfg_musiccoca: float = 0.0,
    cfg_audio: float = 0.0,
    cfg_role: float = 0.0,
) -> list[TrainingBatch]:
    """Build track- and role-balanced validation batches invariant to `batch_size`.

    Allocates ~62.5% of examples (`10/16` at default 16) to the primary deployed role
    (`bass+drums+other` when available) and distributes the remainder across all secondary
    roles, visiting every held-out track round-robin before drawing a second slice from any
    track. Pre-generating the flat list of `n_batches * batch_size` crops keeps the benchmark
    panel identical when `micro_batch_size` changes for a fixed total example count.
    """
    if not val_shards:
        return []
    assert batch_size > 0, f"batch_size must be > 0, got {batch_size}"

    # Exclude pitch-shifted (__p+-N) copies from validation whenever original slices exist
    # so validation loss compares shifted vs. unshifted training arms apples-to-apples.
    orig_val = [s for s in val_shards if not is_pitch_shifted_shard(s.slice_id)]
    eval_pool = orig_val if orig_val else list(val_shards)

    n_batches = num_batches if num_batches is not None else cfg.eval_num_batches
    total_examples = int(n_batches) * int(batch_size)
    if total_examples <= 0:
        return []

    # 1. Round-robin shards across sorted unique track_ids so every track is covered first
    by_track: dict[str, list[LoadedShard]] = {}
    for s in sorted(eval_pool, key=lambda x: (x.track_id, x.slice_id)):
        by_track.setdefault(s.track_id, []).append(s)
    track_keys = sorted(by_track.keys())
    max_per_track = max(len(v) for v in by_track.values())
    track_interleaved: list[LoadedShard] = []
    for sl_i in range(max_per_track):
        for tk in track_keys:
            if sl_i < len(by_track[tk]):
                track_interleaved.append(by_track[tk][sl_i])

    # 2. Build batch_size-independent role schedule (~62.5% primary full-band + secondary cycle)
    global_roles = [
        r for r in cfg.roles if any(r in s.available_roles for s in track_interleaved)
    ]
    if not global_roles:
        return []
    primary_role = "bass+drums+other"
    if primary_role in global_roles and len(global_roles) > 1:
        sec_roles = [r for r in global_roles if r != primary_role]
        n_primary = (
            max(1, min(total_examples - 1, int(round(0.625 * total_examples))))
            if total_examples >= 2
            else 1
        )
        n_sec = total_examples - n_primary
        # Space secondary slots evenly across [0, total_examples)
        sec_positions = {
            int(np.floor((i + 0.5) * total_examples / n_sec)) for i in range(n_sec)
        }
        # Resolve any integer-floor collisions deterministically
        cursor = total_examples - 1
        while len(sec_positions) < n_sec and cursor >= 0:
            sec_positions.add(cursor)
            cursor -= 1
        planned_roles: list[str] = []
        sec_idx = 0
        for pos in range(total_examples):
            if pos in sec_positions:
                planned_roles.append(sec_roles[sec_idx % len(sec_roles)])
                sec_idx += 1
            else:
                planned_roles.append(primary_role)
    else:
        planned_roles = [global_roles[i % len(global_roles)] for i in range(total_examples)]

    w = cfg.window_frames
    rng = np.random.default_rng(cfg.split_seed + 10_007)

    # 3. Materialize flat example list first so crops do not shift with batch_size
    flat_examples: list[tuple[np.ndarray, np.ndarray, np.ndarray, str, str]] = []
    for ex_idx in range(total_examples):
        loaded = track_interleaved[ex_idx % len(track_interleaved)]
        avail = tuple(r for r in cfg.roles if r in loaded.available_roles)
        want_role = planned_roles[ex_idx]
        if want_role in avail:
            role = want_role
        elif primary_role in avail:
            role = primary_role
        else:
            role = avail[ex_idx % len(avail)]

        max_start = max(0, loaded.aligned_frames - w)
        start_frame = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0

        g_win, t_win, s_win, valid = _crop_and_pad_window(
            loaded,
            role=role,
            window_frames=w,
            trim_edge_frames=cfg.trim_edge_frames,
            start_frame=start_frame,
        )
        if 0 <= style_rvq_levels < STYLE_RVQ_LEVELS:
            s_win = np.array(s_win, dtype=np.int32, copy=True)
            s_win[:, style_rvq_levels:] = MASK_TOKEN_RAW

        src_one = pack_encoder_inputs(
            style_tokens=s_win,
            guitar_tokens=g_win,
            role_id=role,
            cfg_musiccoca=cfg_musiccoca,
            cfg_audio=cfg_audio,
            cfg_role=cfg_role,
            num_frames=w,
        )
        tgt_one = encode_target_unique_tokens(t_win)
        flat_examples.append((src_one, tgt_one, valid, loaded.slice_id, role))

    batches: list[TrainingBatch] = []
    for b_i in range(n_batches):
        chunk = flat_examples[b_i * batch_size : (b_i + 1) * batch_size]
        batches.append(
            TrainingBatch(
                source_tokens=np.stack([c[0] for c in chunk], axis=0),
                target_unique_tokens=np.stack([c[1] for c in chunk], axis=0),
                valid_mask=np.stack([c[2] for c in chunk], axis=0),
                slice_ids=tuple(c[3] for c in chunk),
                roles=tuple(c[4] for c in chunk),
            )
        )
    return batches


def summarize_eval_batches(
    batches: Sequence[TrainingBatch],
    val_shards: Sequence[LoadedShard],
    expected_roles: Sequence[str] = (),
) -> dict[str, object]:
    """Summarize track, shard, and role coverage of deterministic validation batches."""
    slice_to_track = {s.slice_id: s.track_id for s in val_shards}
    orig_val = [s for s in val_shards if not is_pitch_shifted_shard(s.slice_id)]
    eval_pool = orig_val if orig_val else list(val_shards)
    total_tracks = len({s.track_id for s in eval_pool})

    role_counts: dict[str, int] = {}
    sampled_slices: set[str] = set()
    sampled_tracks: set[str] = set()
    total_examples = 0
    for eb in batches:
        for sid, role in zip(eb.slice_ids, eb.roles, strict=True):
            total_examples += 1
            sampled_slices.add(sid)
            if sid in slice_to_track:
                sampled_tracks.add(slice_to_track[sid])
            role_counts[role] = role_counts.get(role, 0) + 1

    missing_roles = [r for r in expected_roles if role_counts.get(r, 0) == 0]
    return {
        "num_examples": total_examples,
        "tracks_covered": len(sampled_tracks),
        "total_val_tracks": total_tracks,
        "shards_covered": len(sampled_slices),
        "total_val_shards": len(eval_pool),
        "role_counts": role_counts,
        "missing_roles": missing_roles,
    }
