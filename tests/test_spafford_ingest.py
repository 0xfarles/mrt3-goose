"""Unit tests for Spafford lossless ingestion, SHA-256 dedup, and locked holdouts."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ingest_spafford import (  # noqa: E402
    audit_and_ingest_spafford,
    parse_spafford_metadata,
)


def _write_flac(path: Path, duration_sec: float, sr: int = 48000, freq: float = 220.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration_sec * sr))
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float32)
    wave = np.stack(
        [0.12 * np.sin(2 * np.pi * freq * t), 0.12 * np.sin(2 * np.pi * (freq * 1.5) * t)],
        axis=1,
    )
    sf.write(str(path), wave, sr, format="FLAC", subtype="PCM_16")


def test_parse_spafford_metadata_tags_zero_width_and_live_vol5() -> None:
    date_s, venue, tnum, song = parse_spafford_metadata(
        Path("Spafford - Shelter In Place.flac"),
        tags={
            "album": "Live at Kenny's Westside | 12\u200b-06-26 | Peoria, IL",
            "title": "Shelter In Place",
            "track": "2",
        },
    )
    assert date_s == "2026-12-06"
    assert venue == "Kenny's Westside"
    assert tnum == "02"
    assert song == "Shelter In Place"

    date_v5, venue_v5, tnum_v5, song_v5 = parse_spafford_metadata(
        Path("Spafford - Soundcheck Jam (Live, Vol. 5, 7-18-25).flac"),
        tags={
            "album": "Live, Vol. 5",
            "title": "Soundcheck Jam (Live, Vol. 5, 7/18/25)",
            "track": "9",
        },
    )
    assert date_v5 == "2025-07-18"
    assert venue_v5 == "Live, Vol. 5"
    assert tnum_v5 == "09"
    assert song_v5 == "Soundcheck Jam"


def test_ingest_deduplicates_sha256_and_skips_short(tmp_path: Path) -> None:
    src = tmp_path / "spafford_2026"
    out = tmp_path / "raw_flac_spafford"
    p1 = src / "Spafford - 2026-03-22 Peaks And Beats - 03 Fake The Fate.flac"
    p1_dup = src / "Spafford - 2026-03-22 Peaks And Beats - 03 Fake The Fate (1).flac"
    p_short = src / "Spafford - 2026-03-22 Peaks And Beats - 01 Crowd.flac"
    p_other = src / "Spafford - 2026-03-05 Tally Ho - 01 America.flac"

    _write_flac(p1, duration_sec=10.0, freq=220.0)
    shutil.copy2(p1, p1_dup)
    _write_flac(p_short, duration_sec=2.0, freq=330.0)
    _write_flac(p_other, duration_sec=10.0, freq=440.0)

    rows = audit_and_ingest_spafford(
        src, out, min_duration_sec=5.0, dry_run=False, compute_audio_stats=False
    )
    by_rel = {r.source_rel: r for r in rows}
    assert by_rel[p1.name].status == "keep"
    assert by_rel[p1_dup.name].status == "skip_duplicate"
    assert by_rel[p_short.name].status == "skip_short"
    assert by_rel[p_other.name].status == "keep"

    kept_files = sorted(f.name for f in out.glob("*.flac"))
    assert kept_files == [
        "2026-03-05__Tally_Ho__01_America.flac",
        "2026-03-22__Peaks_And_Beats__03_Fake_The_Fate.flac",
    ]


def test_spafford_holdout_manifest_valid_and_disjoint_from_goose() -> None:
    sp_path = Path("configs/spafford_holdouts.yaml")
    assert sp_path.is_file(), "configs/spafford_holdouts.yaml must exist"
    sp_cfg = yaml.safe_load(sp_path.read_text(encoding="utf-8"))
    ha = set(sp_cfg["holdout_a_unseen_titles"])
    hb = set(sp_cfg["holdout_b_seen_titles_unseen_dates"])
    sp_all = ha | hb
    assert len(ha) == 4
    assert len(hb) == 1
    assert ha.isdisjoint(hb)
    assert all(tid.startswith("raw_flac_spafford__") for tid in sp_all)

    # Disjoint from Goose Stage A and Cotter 2026 holdouts
    for goose_manifest in ("configs/stageA_holdouts.yaml", "configs/cotter_2026_holdouts.yaml"):
        g_path = Path(goose_manifest)
        if g_path.is_file():
            g_cfg = yaml.safe_load(g_path.read_text(encoding="utf-8"))
            g_all = (
                set(g_cfg.get("legacy_2022_val", []))
                | set(g_cfg.get("holdout_a_unseen_titles", []))
                | set(g_cfg.get("holdout_b_seen_titles_unseen_dates", []))
            )
            assert sp_all.isdisjoint(g_all)

    # Also verify load_holdout_manifest parses it cleanly
    from mrt3_goose.train.dataset import load_holdout_manifest

    loaded = load_holdout_manifest(sp_path)
    assert set(loaded["all"]) == sp_all
    assert set(loaded["holdout_a_unseen_titles"]) == ha
    assert set(loaded["holdout_b_seen_titles_unseen_dates"]) == hb
