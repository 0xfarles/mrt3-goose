"""Standalone MusicCoCa-verified prompt selector for Anchor A, Contrast B, and sealed Reserve C.

Enforces Review Finding #2:
  - Reproduces Anchor A strictly from `28.400 s` for `10.0 s` (`bass + drums + other`)
    on `raw_flac_cotter26__2026_04_10_asheville_09_big_modern__s004` (NOT the nearby SQLite
    row at `28.373 s`), asserting exact `k=4` codes `[634, 805, 809, 565]` via standalone
    TFLite `magenta_rt.musiccoca.MusicCoCa` with ZERO MLX model loads or renders.
  - Groups slices by `recording_group_id` (`show_date::normalized_song`) so Anchor A,
    Contrast B, and sealed Reserve C are independent at the recording level.
  - Records full provenance (`window`, `source_stems_sha256`, `window_pcm_sha256`,
    `preprocessing`, `encoder_files_sha256`, full 12 codes, `k=4` mask, BPM, LUFS, RMS,
    texture, and chroma) and documents every exclusion count and reason.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from mrt3_goose.audio import TARGET_SAMPLE_RATE, rms_dbfs
from mrt3_goose.experiments.lufs import integrated_lufs_48k
from mrt3_goose.experiments.schema import relpath_str, sha256_file, sha256_pcm_48k
from mrt3_goose.export.mlx_bench_core import load_stem_window
from mrt3_goose.prompts.index_store import normalize_song_key

ANCHOR_A_SLICE_REL = (
    "data/cotter2026_prep/flac_slices/raw_flac_cotter26__2026_04_10_asheville_09_big_modern__s004"
)
ANCHOR_A_START_SEC = 28.4
ANCHOR_A_DURATION_SEC = 10.0
ANCHOR_A_EXPECTED_K4: list[int] = [634, 805, 809, 565]
ANCHOR_A_SHOW_DATE = "2026-04-10"
ANCHOR_A_SONG = "Big Modern"

PREPROCESSING_ID = (
    "load_stem_window(bass+drums+other,48k)->"
    "magenta_rt.audio.Waveform(48k)->MusicCoCa.embed(pool_across_time=True)"
)


def make_recording_group_id(show_date: str, song: str) -> str:
    """Group adjacent windows, slices, and alternate mixes belonging to the same performance."""
    return f"{show_date.strip()}::{normalize_song_key(song)}"


def _hash_stem_files(slice_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for stem in ("bass", "drums", "other"):
        p = slice_dir / f"{stem}.flac"
        if not p.is_file():
            p = slice_dir / f"{stem}.wav"
        assert p.is_file(), f"Missing stem '{stem}' in {slice_dir}"
        out[p.name] = sha256_file(p)
    return out


def _chroma_summary_12(audio_48k: np.ndarray) -> dict[str, Any]:
    mono = np.mean(audio_48k.astype(np.float64), axis=1)
    n_fft = 4096
    from scipy.signal import stft

    freqs, _, z = stft(
        mono,
        fs=TARGET_SAMPLE_RATE,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft // 2,
        boundary=None,
        padded=False,
    )
    pwr = np.mean(np.abs(z) ** 2, axis=1)
    mask = (freqs >= 80.0) & (freqs <= 4000.0)
    f_c, p_c = freqs[mask], pwr[mask]
    pcs = np.round(69.0 + 12.0 * np.log2(f_c / 440.0)).astype(np.int32) % 12
    chroma = np.zeros(12, dtype=np.float64)
    for pc in range(12):
        idx = pcs == pc
        if np.any(idx):
            chroma[pc] = float(np.sum(p_c[idx]))
    norm = float(np.linalg.norm(chroma))
    if norm > 1e-12:
        chroma = chroma / norm
    names = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
    top3 = np.argsort(chroma)[::-1][:3]
    return {
        "chroma_12": [round(float(x), 4) for x in chroma],
        "top_pitch_classes": [names[int(i)] for i in top3],
    }


class StandaloneMusicCoCaTokenizer:
    """Zero-MLX standalone TFLite MusicCoCa tokenizer matching `FrontierMlxRunner.get_style`."""

    def __init__(self, magenta_home: Path | None = None) -> None:
        if magenta_home is not None:
            self.resource_dir = Path(magenta_home).expanduser() / "resources" / "musiccoca"
        else:
            from magenta_rt import paths as mrt_paths

            self.resource_dir = Path(mrt_paths.magenta_home()) / "resources" / "musiccoca"
        self._model: Any = None
        self._wf_cls: Any = None
        self._encoder_hashes: dict[str, str] | None = None

    def available(self) -> bool:
        req = (
            "audio_preprocessor.tflite",
            "music_encoder.tflite",
            "pretrained_vector_quantizer.tflite",
        )
        return all((self.resource_dir / name).is_file() for name in req)

    def encoder_files_sha256(self) -> dict[str, str]:
        if self._encoder_hashes is None:
            files = (
                "audio_preprocessor.tflite",
                "music_encoder.tflite",
                "pretrained_vector_quantizer.tflite",
            )
            self._encoder_hashes = {
                name: sha256_file(self.resource_dir / name)
                for name in files
                if (self.resource_dir / name).is_file()
            }
        return dict(self._encoder_hashes)

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from magenta_rt import audio as mrt_audio
        from magenta_rt import musiccoca

        self._wf_cls = mrt_audio.Waveform
        self._model = musiccoca.MusicCoCa(resource_dir=self.resource_dir, lazy=False)

    def encode_12_codes(self, audio_48k: np.ndarray) -> list[int]:
        """Encode 48 kHz stereo accompaniment into 12 raw MusicCoCa RVQ tokens."""
        self._ensure_loaded()
        wf = self._wf_cls(np.ascontiguousarray(audio_48k, dtype=np.float32), TARGET_SAMPLE_RATE)
        emb = self._model.embed(wf, pool_across_time=True, use_mapper=False, seed=0)
        toks = [int(x) for x in self._model.tokenize(emb).tolist()]
        assert len(toks) == 12 and all(0 <= t < 1024 for t in toks), f"Bad tokens: {toks}"
        return toks


def _resolve_slice_dir(raw_source_path: str, repo_root: Path) -> Path:
    p = Path(raw_source_path)
    if p.is_dir():
        return p
    # Fallback: try relative to repo_root after stripping leading prefix up to 'data/'
    marker = "data/"
    if marker in raw_source_path:
        rel = raw_source_path[raw_source_path.index(marker) :]
        cand = repo_root / rel
        if cand.is_dir():
            return cand
    return p


def build_prompt_shortlist(
    *,
    repo_root: Path = Path("."),
    prompt_db_path: Path = Path("data/prompt_index.sqlite"),
    magenta_home: Path | None = None,
    encode_musiccoca: bool = True,
    bpm_range: tuple[float, float] = (110.0, 130.0),
    min_quality: float = 0.55,
    max_contrast_b: int = 6,
    max_reserve_c: int = 4,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Verify Anchor A and produce a pre-registered Contrast B & sealed Reserve C shortlist."""
    root = Path(repo_root).resolve()
    anchor_dir = root / ANCHOR_A_SLICE_REL
    assert anchor_dir.is_dir(), f"Anchor A slice directory not found: {anchor_dir}"

    tok_engine = tokenizer
    if encode_musiccoca and tok_engine is None:
        cand_tok = StandaloneMusicCoCaTokenizer(magenta_home=magenta_home)
        if cand_tok.available():
            tok_engine = cand_tok

    verified_codes = tok_engine is not None
    provisional = not verified_codes
    encoder_hashes = tok_engine.encoder_files_sha256() if tok_engine is not None else {}

    # 1. Reproduce Anchor A at EXACT 28.400 s for 10.0 s (bass + drums + other)
    anchor_pcm = load_stem_window(
        anchor_dir,
        ("bass", "drums", "other"),
        ANCHOR_A_START_SEC,
        ANCHOR_A_DURATION_SEC,
    )
    anchor_stems_sha = _hash_stem_files(anchor_dir)
    anchor_pcm_sha = sha256_pcm_48k(anchor_pcm)
    anchor_lufs = integrated_lufs_48k(anchor_pcm)
    anchor_rms = round(float(rms_dbfs(anchor_pcm)), 3)
    anchor_chroma = _chroma_summary_12(anchor_pcm)
    anchor_group = make_recording_group_id(ANCHOR_A_SHOW_DATE, ANCHOR_A_SONG)

    if tok_engine is not None:
        anchor_codes_12 = tok_engine.encode_12_codes(anchor_pcm)
        assert anchor_codes_12[:4] == ANCHOR_A_EXPECTED_K4, (
            f"Anchor A MusicCoCa reproduction mismatch! Got {anchor_codes_12[:4]}, "
            f"expected {ANCHOR_A_EXPECTED_K4}"
        )
    else:
        anchor_codes_12 = None

    anchor_record: dict[str, Any] = {
        "prompt_role": "anchor_A",
        "slice_id": anchor_dir.name,
        "slice_relpath": relpath_str(anchor_dir, root),
        "recording_group_id": anchor_group,
        "show_date": ANCHOR_A_SHOW_DATE,
        "song": ANCHOR_A_SONG,
        "start_sec": ANCHOR_A_START_SEC,
        "duration_sec": ANCHOR_A_DURATION_SEC,
        "stems_used": ["bass", "drums", "other"],
        "source_stems_sha256": anchor_stems_sha,
        "window_pcm_sha256": anchor_pcm_sha,
        "rms_dbfs": anchor_rms,
        "integrated_lufs": anchor_lufs,
        "harmony_summary": anchor_chroma,
        "codes_12": anchor_codes_12,
        "effective_k4": anchor_codes_12[:4] if anchor_codes_12 else list(ANCHOR_A_EXPECTED_K4),
        "style_mask_12": [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        "anchor_k4_verified_exact": bool(
            anchor_codes_12 is not None and anchor_codes_12[:4] == ANCHOR_A_EXPECTED_K4
        ),
        "note": (
            "Exact 28.400 s window from suggest_release.py "
            "(distinct from nearby 28.373 s SQLite row)"
        ),
    }

    # 2. Query SQLite prompt index (read-only) and log every exclusion
    db_file = Path(prompt_db_path)
    if not db_file.is_absolute():
        db_file = root / db_file
    assert db_file.is_file(), f"Prompt index SQLite not found: {db_file}"

    exclusions: dict[str, int] = {
        "dismissed": 0,
        "not_demixed_accomp": 0,
        "bpm_out_of_range": 0,
        "below_min_quality": 0,
        "same_recording_group_as_anchor_A": 0,
        "same_show_as_anchor_A": 0,
        "missing_or_short_stems": 0,
        "lufs_too_quiet_lt_m35": 0,
        "duplicate_recording_group": 0,
        "duplicate_k4_prefix": 0,
    }

    conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT w.window_id, w.track_id, w.start_sec, w.duration_sec, w.vibe,
                   w.quality_score, w.pulse_score, w.bpm, w.rms_dbfs, w.rms_std_db,
                   w.bass_pct, w.mid_pct, w.high_pct, w.spectral_flatness,
                   w.keys_active, w.keys_rel_db, w.dismissed,
                   t.source_mode, t.source_path, t.show_date, t.venue, t.song
            FROM windows w
            JOIN tracks t ON w.track_id = t.track_id
            ORDER BY w.quality_score DESC, w.window_id ASC
            """
        ).fetchall()
    finally:
        conn.close()

    total_rows = len(rows)
    eligible_by_group: dict[str, list[dict[str, Any]]] = {}

    for r in rows:
        if int(r["dismissed"]) != 0:
            exclusions["dismissed"] += 1
            continue
        if str(r["source_mode"]) != "demixed_accomp":
            exclusions["not_demixed_accomp"] += 1
            continue
        bpm_val = float(r["bpm"])
        if not (bpm_range[0] <= bpm_val <= bpm_range[1]):
            exclusions["bpm_out_of_range"] += 1
            continue
        if float(r["quality_score"]) < float(min_quality):
            exclusions["below_min_quality"] += 1
            continue
        show_date = str(r["show_date"])
        song = str(r["song"])
        rec_group = make_recording_group_id(show_date, song)
        if rec_group == anchor_group:
            exclusions["same_recording_group_as_anchor_A"] += 1
            continue
        if show_date == ANCHOR_A_SHOW_DATE:
            exclusions["same_show_as_anchor_A"] += 1
            continue

        sdir = _resolve_slice_dir(str(r["source_path"]), root)
        if not sdir.is_dir():
            exclusions["missing_or_short_stems"] += 1
            continue
        eligible_by_group.setdefault(rec_group, []).append(
            {
                "window_id": int(r["window_id"]),
                "track_id": str(r["track_id"]),
                "slice_dir": sdir,
                "slice_id": sdir.name,
                "recording_group_id": rec_group,
                "show_date": show_date,
                "venue": str(r["venue"]),
                "song": song,
                "start_sec": round(float(r["start_sec"]), 3),
                "duration_sec": round(float(r["duration_sec"]), 3),
                "vibe": str(r["vibe"]),
                "quality_score": round(float(r["quality_score"]), 4),
                "pulse_score": round(float(r["pulse_score"]), 4),
                "bpm": round(bpm_val, 2),
                "index_rms_dbfs": round(float(r["rms_dbfs"]), 2),
                "bass_pct": round(float(r["bass_pct"]), 1),
                "mid_pct": round(float(r["mid_pct"]), 1),
                "high_pct": round(float(r["high_pct"]), 1),
                "spectral_flatness": round(float(r["spectral_flatness"]), 4),
                "keys_active": bool(r["keys_active"]),
                "keys_rel_db": (
                    round(float(r["keys_rel_db"]), 2) if r["keys_rel_db"] is not None else None
                ),
            }
        )

    # Pick top 1 window per distinct recording group, stratified across contrasting vibes
    best_per_group: list[dict[str, Any]] = []
    for rec_group in sorted(eligible_by_group.keys()):
        group_rows = eligible_by_group[rec_group]
        exclusions["duplicate_recording_group"] += max(0, len(group_rows) - 1)
        # Prefer windows close to Anchor A's RMS and high quality
        group_rows.sort(
            key=lambda x: (
                -x["quality_score"],
                abs(x["index_rms_dbfs"] - anchor_rms),
                x["window_id"],
            )
        )
        best_per_group.append(group_rows[0])

    # Order pool for textural contrast: sparse/quiet first, then diverse groove/build/peak
    vibe_buckets: dict[str, list[dict[str, Any]]] = {}
    for item in best_per_group:
        vibe_buckets.setdefault(item["vibe"], []).append(item)
    for items in vibe_buckets.values():
        items.sort(
            key=lambda x: (-x["quality_score"], abs(x["bpm"] - 120.0), x["recording_group_id"])
        )

    # Interleave vibes so Contrast B offers genuine sparse/keys vs. driving/groove options
    interleaved: list[dict[str, Any]] = []
    vibe_order = ("quiet", "groove", "build", "peak")
    max_len = max((len(v) for v in vibe_buckets.values()), default=0)
    for idx in range(max_len):
        for vb in vibe_order:
            bucket = vibe_buckets.get(vb, [])
            if idx < len(bucket):
                interleaved.append(bucket[idx])

    seen_k4: set[tuple[int, ...]] = {tuple(anchor_record["effective_k4"])}
    used_groups: set[str] = {anchor_group}
    used_shows_for_reserve: set[str] = {ANCHOR_A_SHOW_DATE}
    materialized: list[dict[str, Any]] = []
    need_total = max_contrast_b + max_reserve_c

    for item in interleaved:
        if len(materialized) >= need_total:
            break
        sdir = item["slice_dir"]
        try:
            pcm = load_stem_window(
                sdir,
                ("bass", "drums", "other"),
                float(item["start_sec"]),
                ANCHOR_A_DURATION_SEC,
            )
        except Exception:
            exclusions["missing_or_short_stems"] += 1
            continue

        lufs = integrated_lufs_48k(pcm)
        if lufs is None or lufs < -35.0:
            exclusions["lufs_too_quiet_lt_m35"] += 1
            continue

        codes_12: list[int] | None = None
        eff_k4: list[int] | None = None
        if tok_engine is not None:
            codes_12 = tok_engine.encode_12_codes(pcm)
            eff_k4 = codes_12[:4]
            if tuple(eff_k4) in seen_k4:
                exclusions["duplicate_k4_prefix"] += 1
                continue
            seen_k4.add(tuple(eff_k4))

        stems_sha = _hash_stem_files(sdir)
        pcm_sha = sha256_pcm_48k(pcm)
        chroma = _chroma_summary_12(pcm)
        used_groups.add(item["recording_group_id"])
        materialized.append(
            {
                "window_id": item["window_id"],
                "slice_id": item["slice_id"],
                "slice_relpath": relpath_str(sdir, root),
                "recording_group_id": item["recording_group_id"],
                "show_date": item["show_date"],
                "venue": item["venue"],
                "song": item["song"],
                "start_sec": item["start_sec"],
                "duration_sec": ANCHOR_A_DURATION_SEC,
                "stems_used": ["bass", "drums", "other"],
                "source_stems_sha256": stems_sha,
                "window_pcm_sha256": pcm_sha,
                "vibe": item["vibe"],
                "bpm": item["bpm"],
                "quality_score": item["quality_score"],
                "pulse_score": item["pulse_score"],
                "rms_dbfs": round(float(rms_dbfs(pcm)), 3),
                "integrated_lufs": lufs,
                "bass_pct": item["bass_pct"],
                "mid_pct": item["mid_pct"],
                "high_pct": item["high_pct"],
                "spectral_flatness": item["spectral_flatness"],
                "keys_active": item["keys_active"],
                "keys_rel_db": item["keys_rel_db"],
                "harmony_summary": chroma,
                "codes_12": codes_12,
                "effective_k4": eff_k4,
                "style_mask_12": [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            }
        )

    contrast_b = materialized[:max_contrast_b]
    b_groups = {c["recording_group_id"] for c in contrast_b}
    b_shows = {c["show_date"] for c in contrast_b}
    used_shows_for_reserve.update(b_shows)

    # Reserve C candidates must be independent at the recording level from A and all B candidates
    reserve_c: list[dict[str, Any]] = []
    for c in materialized[max_contrast_b:]:
        assert c["recording_group_id"] != anchor_group and c["recording_group_id"] not in b_groups
        reserve_c.append(
            {
                **c,
                "prompt_role": "reserve_C_sealed",
                "sealed_from_development_renders": True,
                "independent_show_from_A_and_B_shortlist": c["show_date"]
                not in used_shows_for_reserve,
            }
        )
    for idx, c in enumerate(contrast_b, start=1):
        c["candidate_id"] = f"B{idx}"
        c["prompt_role"] = "contrast_B_candidate"
    for idx, c in enumerate(reserve_c, start=1):
        c["candidate_id"] = f"C{idx}"

    return {
        "schema": "mrt3.experiment.prompt_shortlist.v1",
        "provisional": provisional,
        "musiccoca_verified": verified_codes,
        "zero_mlx_renders_used": True,
        "preprocessing": PREPROCESSING_ID,
        "encoder_files_sha256": encoder_hashes,
        "selection_criteria": {
            "source_mode": "demixed_accomp",
            "bpm_range": list(bpm_range),
            "min_quality": min_quality,
            "min_integrated_lufs": -35.0,
            "recording_level_independence": (
                "distinct show_date::normalized_song across A, B, and C"
            ),
            "distinct_k4_prefix_required": verified_codes,
        },
        "pool_audit": {
            "total_index_windows": total_rows,
            "eligible_distinct_recording_groups": len(best_per_group),
            "exclusions": exclusions,
        },
        "anchor_A": anchor_record,
        "contrast_B_candidates": contrast_b,
        "reserve_C_candidates_sealed": reserve_c,
    }
