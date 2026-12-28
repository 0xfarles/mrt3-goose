"""Unit tests for Cotter 2026 corpus ingestion hygiene and locked holdout manifests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ingest_batch_2026 import audit_and_ingest  # noqa: E402


def _write_flac(path: Path, duration_sec: float, sr: int = 48000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration_sec * sr))
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float32)
    wave = np.stack([0.1 * np.sin(2 * np.pi * 220 * t), 0.1 * np.sin(2 * np.pi * 330 * t)], axis=1)
    sf.write(str(path), wave, sr, format="FLAC", subtype="PCM_24")


def test_ingest_excludes_unseen8_and_short_tracks(tmp_path: Path) -> None:
    src = tmp_path / "src"
    out = tmp_path / "raw_flac_cotter26"
    _write_flac(
        src / "Goose - 2026-04-10 Asheville NC - 08 Elmeg The Wise.flac",
        duration_sec=10.0,
    )
    _write_flac(
        src / "Goose - 2026-04-10 Asheville NC - 07 So Ready.flac",
        duration_sec=10.0,
    )
    _write_flac(
        src / "Goose - 2026-04-10 Asheville NC - 01 MEDIA.flac",
        duration_sec=2.0,
    )

    rows = audit_and_ingest(
        src, out, min_duration_sec=5.0, dry_run=False, compute_audio_stats=False
    )
    by_song = {r.song: r for r in rows}
    assert by_song["Elmeg The Wise"].status == "keep"
    assert by_song["So Ready"].status == "skip_unseen"
    assert by_song["MEDIA"].status == "skip_short"
    assert (out / "2026-04-10__Asheville__08_Elmeg_The_Wise.flac").is_file()
    assert not (out / "2026-04-10__Asheville__07_So_Ready.flac").exists()


def test_cotter_holdout_manifests_load_and_have_zero_stagea_overlap() -> None:
    c_cfg = yaml.safe_load(Path("configs/cotter_2026_holdouts.yaml").read_text(encoding="utf-8"))
    comb_cfg = yaml.safe_load(
        Path("configs/combined_ben_cotter26_holdouts.yaml").read_text(encoding="utf-8")
    )
    stagea_cfg = yaml.safe_load(Path("configs/stageA_holdouts.yaml").read_text(encoding="utf-8"))

    c_all = set(c_cfg["holdout_a_unseen_titles"]) | set(c_cfg["holdout_b_seen_titles_unseen_dates"])
    sa_all = (
        set(stagea_cfg["legacy_2022_val"])
        | set(stagea_cfg["holdout_a_unseen_titles"])
        | set(stagea_cfg["holdout_b_seen_titles_unseen_dates"])
    )
    comb_all = (
        set(comb_cfg["legacy_2022_val"])
        | set(comb_cfg["holdout_a_unseen_titles"])
        | set(comb_cfg["holdout_b_seen_titles_unseen_dates"])
    )

    assert len(c_all) == 5
    assert c_all.isdisjoint(sa_all)
    assert comb_all == (c_all | sa_all)
