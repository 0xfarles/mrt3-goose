"""Local corpus inventory, duplicate performance grouping, split isolation, and timeline mapping.

Strictly read-only over `audio/`, `data/`, and `configs/`. Groups duplicate copies of the
same live performance before sampling, preserves all locked holdouts (`split == 'holdout'`),
and maps every contiguous stem interval (`full_track_stems` and `slice_stems`) onto the
authoritative original-sample timeline without inferring continuity across gaps.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import soundfile as sf
import yaml

from mrt3_goose.transitions.timebase import (
    ANALYSIS_VERSION,
    TARGET_SR_48K,
    compute_audio_fingerprint,
    compute_stem_dir_fingerprint,
    s48k_to_orig,
)

# Six varied training performances spanning Cotter-era Goose (2026), Spafford (2025-2026),
# and earlier Ben-era Goose (2022 & 2023), covering:
#   1. Long multi-stage build (Cotter 2026 Elmeg The Wise, 96 kHz orig)
#   2. Difficult bleed/slicing funk-to-space jam (Cotter 2026 Thatch, 96 kHz orig, green+yellow+red)
#   3. Multi-feel jam WITH full-track unsliced 6-stem ground truth (Spafford 2026 Shelter In Place)
#   4. Steady trance/pocket vamp at 44.1 kHz orig SR (Spafford 2025 Pursuit of Trance)
#   5. Sustained comparable-level feel changes (Ben-era 2023 Echo of a Rose, 8/8 groove slices)
#   6. 5-piece aux-percussion disco-funk WITH full-track 6-stem GT (Ben-era 2022 Beethoven)
DEFAULT_PILOT_PERFORMANCE_IDS: tuple[str, ...] = (
    "goose__2026-04-10__elmeg_the_wise",
    "goose__2026-06-24__thatch",
    "spafford__2026-12-06__shelter_in_place",
    "spafford__2025-03-19__pursuit_of_trance",
    "goose__2023-03-24__echo_of_a_rose",
    "goose__2022-01-29__a_fifth_of_beethoven",
)

_DATE_RE = re.compile(r"(20[12]\d)[-_](\d{2})[-_](\d{2})")
_GOO_SHORT_RE = re.compile(r"goo(\d{2})(\d{2})(\d{2})d\d+[_-]\d+[_-](.+)", re.IGNORECASE)


def normalize_song_slug(raw: str) -> str:
    """Normalize a song title or filename tail into a canonical comparison slug."""
    s = raw.strip().lower()
    s = re.sub(r"\.(flac|wav|mp3|npz)$", "", s)
    s = re.sub(r"__s\d{3}$", "", s)
    s = re.sub(r"^(goose|spafford)[_\s-]+", "", s)
    s = re.sub(r"^20[12]\d[-_]\d{2}[-_]\d{2}[_\s-]*", "", s)
    # Strip leading track numbers like '08_elmeg' or '13 - This Old Sea'
    s = re.sub(r"^\d{1,2}(?:[._\s-]+)", "", s)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def parse_date_and_song_from_track_id(track_id: str) -> tuple[str, str, str]:
    """Extract `(band, show_date_or_unknown, song_slug)` from a repository `track_id`."""
    tid = track_id.strip()
    low = tid.lower()
    band = "spafford" if "spafford" in low else "goose"

    m_goo = _GOO_SHORT_RE.search(low)
    if m_goo:
        yr, mo, dy, tail = m_goo.groups()
        return band, f"20{yr}-{mo}-{dy}", normalize_song_slug(tail)

    m_date = _DATE_RE.search(low)
    show_date = f"{m_date.group(1)}-{m_date.group(2)}-{m_date.group(3)}" if m_date else "unknown"

    tail = low.split("__")[-1]
    if m_date:
        idx = tail.find(m_date.group(0))
        if idx >= 0:
            tail = tail[idx + len(m_date.group(0)) :].lstrip("_- ")
    # Look for 2-digit track number separator `_08_elmeg_the_wise`
    m_trk = re.search(r"(?:^|_)(\d{2})_([a-z0-9_]+)$", tail)
    if m_trk:
        song_slug = normalize_song_slug(m_trk.group(2))
    else:
        song_slug = normalize_song_slug(tail)
    return band, show_date, song_slug


def infer_era(band: str, show_date: str, track_id: str) -> str:
    """Classify recording era (`cotter_2026`, `spafford_2025_2026`, `ben_2023`, `ben_2022`)."""
    if band == "spafford":
        return "spafford_2025_2026"
    if show_date.startswith("2026") or "cotter26" in track_id.lower():
        return "cotter_2026"
    if show_date.startswith("2023") or "stagea" in track_id.lower():
        return "ben_2023"
    if show_date.startswith("2022") or "2022" in track_id.lower():
        return "ben_2022"
    if show_date.startswith("2024"):
        return "cotter_2024"
    return "goose_earlier"


@dataclass
class ContiguousStemSource:
    """A single contiguous demixed stem interval (either a slice or full-track stems)."""

    source_id: str
    performance_id: str
    track_id: str
    kind: str  # "slice_stems" | "full_track_stems"
    stem_dir: str
    orig_sr: int
    start_sample_48k: int
    end_sample_48k: int
    orig_start_sample: int
    orig_end_sample: int
    duration_sec: float
    qa_bucket: str  # "green" | "yellow" | "red" | "full_track_unbucketed"
    qa_provenance: dict[str, Any] = field(default_factory=dict)
    shard_path: str | None = None
    offset_verified: bool = True
    unresolved_offset_flag: bool = False
    parity_ok: bool = True
    bleed_flag: bool = False
    fingerprint: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PerformanceRecord:
    """Canonical deduplicated live performance linking raw mix(es), slices, and full stems."""

    performance_id: str
    band: str
    era: str
    show_date: str
    venue: str
    song: str
    song_slug: str
    split: str  # "train" | "holdout"
    holdout_reason: str | None
    primary_track_id: str
    grouped_track_ids: list[str]
    authoritative_mix_path: str | None
    duplicate_mix_paths: list[str]
    orig_sr: int
    orig_total_samples: int
    duration_sec: float
    mix_fingerprint: dict[str, Any]
    full_track_stems: list[ContiguousStemSource] = field(default_factory=list)
    slice_stems: list[ContiguousStemSource] = field(default_factory=list)
    dropped_qa_slices: list[dict[str, Any]] = field(default_factory=list)
    missing_intervals_orig: list[tuple[int, int]] = field(default_factory=list)
    stem_coverage_ratio: float = 0.0
    pilot_role_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["analysis_version"] = ANALYSIS_VERSION
        return d


def load_locked_holdouts(repo_root: Path) -> tuple[set[str], dict[str, str]]:
    """Load all locked track-level and slice-level holdouts across configs."""
    holdout_track_ids: set[str] = set()
    reasons: dict[str, str] = {}
    cfg_dir = Path(repo_root) / "configs"
    yaml_files = [
        "cotter_2026_holdouts.yaml",
        "spafford_holdouts.yaml",
        "stageA_holdouts.yaml",
        "combined_ben_cotter26_holdouts.yaml",
        "val_v1_frozen.yaml",
    ]
    for fname in yaml_files:
        fp = cfg_dir / fname
        if not fp.is_file():
            continue
        data = yaml.safe_load(fp.read_text(encoding="utf-8")) or {}
        for key, val in data.items():
            if not isinstance(val, list):
                continue
            for item in val:
                s_item = str(item).strip()
                tid = re.sub(r"__s\d{3}$", "", s_item)
                holdout_track_ids.add(tid)
                reasons.setdefault(tid, f"{fname}:{key}")

    stagea_json = cfg_dir / "stageA_manifest.json"
    if stagea_json.is_file():
        sm = json.loads(stagea_json.read_text(encoding="utf-8"))
        for trk in sm.get("tracks", []):
            if trk.get("split") != "train":
                tid = str(trk["track_id"])
                holdout_track_ids.add(tid)
                reasons.setdefault(tid, f"stageA_manifest.json:{trk.get('split')}")
    return holdout_track_ids, reasons


def _collect_all_qa_manifests(repo_root: Path) -> dict[str, tuple[str, dict[str, Any]]]:
    """Return `slice_id -> (manifest_rel_path, slice_dict)` across all local QA manifests."""
    data_dir = Path(repo_root) / "data"
    candidates = (
        sorted((data_dir / "cotter2026_prep" / "qa_manifests").rglob("qa_manifest.json"))
        + sorted((data_dir / "spafford26_prep").rglob("qa_manifest.json"))
        + sorted((data_dir / "archive_vast" / "qa_json").rglob("qa_manifest.json"))
        + sorted((data_dir / "qa").glob("qa_manifest.json"))
        + sorted((data_dir / "spafford_probe" / "qa_strict_clean_guitar").glob("qa_manifest.json"))
    )
    out: dict[str, tuple[str, dict[str, Any]]] = {}
    for mp in candidates:
        if not mp.is_file():
            continue
        rel = str(mp.relative_to(repo_root))
        payload = json.loads(mp.read_text(encoding="utf-8"))
        for s in payload.get("slices", []):
            sid = str(s["slice_id"])
            out.setdefault(sid, (rel, s))
    return out


def _collect_shard_paths(repo_root: Path) -> dict[str, str]:
    """Map `slice_id -> shard_rel_path` across local shard folders."""
    data_dir = Path(repo_root) / "data"
    shard_dirs = [
        "shards_cotter2026",
        "shards_spafford26",
        "shards_stageA_plus",
        "shards_stageA",
        "shards_2022",
        "shards",
    ]
    out: dict[str, str] = {}
    for dname in shard_dirs:
        dp = data_dir / dname
        if not dp.is_dir():
            continue
        for npz in sorted(dp.glob("*.npz")):
            out.setdefault(npz.stem, str(npz.relative_to(repo_root)))
    return out


def _compute_missing_intervals(
    total_orig_samples: int, covered: list[tuple[int, int]]
) -> tuple[list[tuple[int, int]], float]:
    """Compute uncovered `[start, end)` intervals on `[0, total_orig_samples)` and coverage."""
    if total_orig_samples <= 0:
        return [], 0.0
    if not covered:
        return [(0, total_orig_samples)], 0.0
    intervals = sorted(
        (max(0, min(total_orig_samples, a)), max(0, min(total_orig_samples, b)))
        for a, b in covered
        if b > a
    )
    merged: list[tuple[int, int]] = []
    for a, b in intervals:
        if not merged or a > merged[-1][1]:
            merged.append((a, b))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
    gaps: list[tuple[int, int]] = []
    cursor = 0
    covered_samples = 0
    for a, b in merged:
        if a > cursor:
            gaps.append((cursor, a))
        covered_samples += b - a
        cursor = b
    if cursor < total_orig_samples:
        gaps.append((cursor, total_orig_samples))
    return gaps, round(covered_samples / float(total_orig_samples), 4)


def build_corpus_inventory(
    repo_root: Path,
    *,
    fingerprint_pilot_only: set[str] | None = None,
) -> dict[str, PerformanceRecord]:
    """Discover, deduplicate, and split-tag all local performances."""
    root = Path(repo_root)
    holdout_tids, holdout_reasons = load_locked_holdouts(root)
    qa_by_slice = _collect_all_qa_manifests(root)
    shards_by_slice = _collect_shard_paths(root)

    records: dict[str, PerformanceRecord] = {}
    track_to_perf: dict[str, str] = {}

    def _register_perf(
        *,
        band: str,
        show_date: str,
        venue: str,
        song: str,
        track_id: str,
        mix_paths: list[Path],
        explicit_split: str | None = None,
    ) -> PerformanceRecord:
        song_slug = normalize_song_slug(song)
        perf_id = f"{band}__{show_date}__{song_slug}"
        existing_mixes = [p for p in mix_paths if p.is_file()]
        is_ho = (track_id in holdout_tids) or (explicit_split not in (None, "train"))
        ho_reason = holdout_reasons.get(track_id) or (
            f"manifest_split:{explicit_split}" if is_ho and explicit_split else None
        )
        if perf_id in records:
            rec = records[perf_id]
            if track_id not in rec.grouped_track_ids:
                rec.grouped_track_ids.append(track_id)
            if is_ho:
                rec.split = "holdout"
                rec.holdout_reason = rec.holdout_reason or ho_reason
            for mp in existing_mixes:
                rel = str(mp.relative_to(root))
                if rel != rec.authoritative_mix_path and rel not in rec.duplicate_mix_paths:
                    # Prefer higher original sample rate as authoritative
                    info_new = sf.info(str(mp))
                    if rec.authoritative_mix_path is None or info_new.samplerate > rec.orig_sr:
                        if rec.authoritative_mix_path is not None:
                            rec.duplicate_mix_paths.append(rec.authoritative_mix_path)
                        rec.authoritative_mix_path = rel
                        rec.orig_sr = int(info_new.samplerate)
                        rec.orig_total_samples = int(info_new.frames)
                        rec.duration_sec = round(info_new.frames / float(info_new.samplerate), 3)
                    else:
                        rec.duplicate_mix_paths.append(rel)
            track_to_perf[track_id] = perf_id
            return rec

        auth_rel: str | None = None
        dups: list[str] = []
        orig_sr = TARGET_SR_48K
        orig_frames = 0
        dur_sec = 0.0
        # Sort candidate mixes by sample rate descending so original 96k beats downsampled 48k
        scored_mixes: list[tuple[int, Path, Any]] = []
        for mp in existing_mixes:
            inf = sf.info(str(mp))
            scored_mixes.append((int(inf.samplerate), mp, inf))
        scored_mixes.sort(key=lambda x: (-x[0], str(x[1])))
        if scored_mixes:
            orig_sr, auth_p, auth_inf = scored_mixes[0]
            auth_rel = str(auth_p.relative_to(root))
            orig_frames = int(auth_inf.frames)
            dur_sec = round(orig_frames / float(orig_sr), 3)
            dups = [str(x[1].relative_to(root)) for x in scored_mixes[1:]]

        rec = PerformanceRecord(
            performance_id=perf_id,
            band=band,
            era=infer_era(band, show_date, track_id),
            show_date=show_date,
            venue=venue,
            song=song,
            song_slug=song_slug,
            split="holdout" if is_ho else "train",
            holdout_reason=ho_reason if is_ho else None,
            primary_track_id=track_id,
            grouped_track_ids=[track_id],
            authoritative_mix_path=auth_rel,
            duplicate_mix_paths=dups,
            orig_sr=orig_sr,
            orig_total_samples=orig_frames,
            duration_sec=dur_sec,
            mix_fingerprint={},
        )
        records[perf_id] = rec
        track_to_perf[track_id] = perf_id
        return rec

    # 1. Cotter 2026 manifest (46 kept tracks; pairs 96 kHz raw + 48 kHz copy + batch_2026 original)
    cotter_m = root / "data" / "cotter2026_ingest_manifest.json"
    if cotter_m.is_file():
        for r in json.loads(cotter_m.read_text(encoding="utf-8")):
            if r.get("status") != "keep":
                continue
            cname = str(r["canonical_name"])
            mixes = [
                root / "audio" / "raw_flac_cotter26" / cname,
                root / "audio" / "raw_flac_cotter26_48k" / cname,
                root / "audio" / "batch_2026" / str(r.get("source_rel", "")),
            ]
            _register_perf(
                band="goose",
                show_date=str(r["date"]),
                venue=str(r.get("venue", "")),
                song=str(r["song"]),
                track_id=str(r["track_id"]),
                mix_paths=mixes,
            )

    # 2. Spafford 2025-2026 manifest (31 kept tracks; pairs raw_flac_spafford + spafford_2026)
    spaf_m = root / "data" / "spafford_curation" / "spafford_ingest_audit.json"
    if spaf_m.is_file():
        for r in json.loads(spaf_m.read_text(encoding="utf-8")):
            if r.get("status") != "keep":
                continue
            cname = str(r["canonical_name"])
            mixes = [
                root / "audio" / "raw_flac_spafford" / cname,
                root / "audio" / "spafford_2026" / str(r.get("source_rel", "")),
            ]
            _register_perf(
                band="spafford",
                show_date=str(r["date"]),
                venue=str(r.get("venue", "")),
                song=str(r["song"]),
                track_id=str(r["track_id"]),
                mix_paths=mixes,
            )

    # 3. Ben-era 2023 Stage A manifest (60 tracks)
    stagea_m = root / "configs" / "stageA_manifest.json"
    if stagea_m.is_file():
        sm = json.loads(stagea_m.read_text(encoding="utf-8"))
        for r in sm.get("tracks", []):
            src_p = root / str(r["source_path"])
            _register_perf(
                band="goose",
                show_date=str(r["show_date"]),
                venue="Stage A 2023 Soundboard",
                song=str(r["title"]),
                track_id=str(r["track_id"]),
                mix_paths=[src_p],
                explicit_split=str(r.get("split", "train")),
            )

    # 4. Ben-era 2022 full-track stems in `data/stems/` + matching raw FLACs in `audio/`
    stems_2022 = root / "data" / "stems"
    if stems_2022.is_dir():
        raw_2022_Candidates = list((root / "audio").glob("Goose - 2022-01-*/*.flac"))
        for sdir in sorted(stems_2022.iterdir()):
            if not sdir.is_dir() or sdir.name.startswith("."):
                continue
            band, dt, s_slug = parse_date_and_song_from_track_id(sdir.name)
            matched_raw = [
                p
                for p in raw_2022_Candidates
                if dt.replace("-", "-") in str(p) and s_slug in normalize_song_slug(p.stem)
            ]
            rec = _register_perf(
                band=band,
                show_date=dt,
                venue="San Francisco, CA (2022)",
                song=s_slug.replace("_", " ").title(),
                track_id=sdir.name,
                mix_paths=matched_raw,
            )
            stem_fp = compute_stem_dir_fingerprint(sdir)
            frames_48k = int(stem_fp["frames_48k"])
            if rec.orig_total_samples == 0 and frames_48k > 0:
                rec.orig_total_samples = frames_48k
                rec.duration_sec = round(frames_48k / float(TARGET_SR_48K), 3)
            orig_end = (
                rec.orig_total_samples
                if rec.orig_total_samples > 0
                else s48k_to_orig(frames_48k, rec.orig_sr)
            )
            rec.full_track_stems.append(
                ContiguousStemSource(
                    source_id=f"{sdir.name}__full_stems",
                    performance_id=rec.performance_id,
                    track_id=sdir.name,
                    kind="full_track_stems",
                    stem_dir=str(sdir.relative_to(root)),
                    orig_sr=rec.orig_sr,
                    start_sample_48k=0,
                    end_sample_48k=frames_48k,
                    orig_start_sample=0,
                    orig_end_sample=orig_end,
                    duration_sec=round(frames_48k / float(TARGET_SR_48K), 3),
                    qa_bucket="full_track_unbucketed",
                    qa_provenance={"origin": "data/stems"},
                    offset_verified=True,
                    parity_ok=bool(stem_fp["parity_ok"]),
                    fingerprint=stem_fp,
                )
            )

    # 5. Spafford full-track probe stems (`spafford_2026__spafford_shelter_in_place`) -> group!
    spaf_full_root = root / "data" / "spafford_probe" / "stems_strict_clean_guitar"
    if spaf_full_root.is_dir():
        for sdir in sorted(spaf_full_root.iterdir()):
            if not sdir.is_dir() or sdir.name.startswith("_"):
                continue
            _, _, s_slug = parse_date_and_song_from_track_id(sdir.name)
            stem_fp = compute_stem_dir_fingerprint(sdir)
            frames_48k = int(stem_fp["frames_48k"])
            dur_s = frames_48k / float(TARGET_SR_48K)
            # Match against existing dated Spafford performance by song slug + duration within 1.5s
            target_rec: PerformanceRecord | None = None
            for cand in records.values():
                if (
                    cand.band == "spafford"
                    and cand.song_slug == s_slug
                    and abs(cand.duration_sec - dur_s) <= 1.5
                ):
                    target_rec = cand
                    break
            if target_rec is not None:
                if sdir.name not in target_rec.grouped_track_ids:
                    target_rec.grouped_track_ids.append(sdir.name)
                track_to_perf[sdir.name] = target_rec.performance_id
                target_rec.full_track_stems.append(
                    ContiguousStemSource(
                        source_id=f"{sdir.name}__full_stems",
                        performance_id=target_rec.performance_id,
                        track_id=sdir.name,
                        kind="full_track_stems",
                        stem_dir=str(sdir.relative_to(root)),
                        orig_sr=target_rec.orig_sr,
                        start_sample_48k=0,
                        end_sample_48k=frames_48k,
                        orig_start_sample=0,
                        orig_end_sample=target_rec.orig_total_samples,
                        duration_sec=round(dur_s, 3),
                        qa_bucket="full_track_unbucketed",
                        qa_provenance={
                            "origin": "data/spafford_probe/stems_strict_clean_guitar",
                            "grouped_by": "song_slug_and_duration",
                        },
                        offset_verified=True,
                        parity_ok=bool(stem_fp["parity_ok"]),
                        fingerprint=stem_fp,
                    )
                )

    # 6. Attach all physical slice directories on disk + dropped QA slices from manifests
    slice_roots = [
        ("green", root / "data" / "cotter2026_prep" / "flac_slices"),
        ("yellow", root / "data" / "cotter2026_prep" / "flac_slices_yellow"),
        ("green", root / "data" / "spafford26_prep" / "flac_slices"),
        ("yellow", root / "data" / "spafford26_prep" / "flac_slices_yellow"),
        ("green", root / "data" / "stageA_plus_prep" / "flac_slices"),
        ("green", root / "data" / "stageA_prep" / "flac_slices"),
        ("green", root / "data" / "qa" / "slices"),
    ]
    seen_slice_ids_per_perf: dict[str, set[str]] = {}
    for default_bucket, sroot in slice_roots:
        if not sroot.is_dir():
            continue
        for sdir in sorted(sroot.iterdir()):
            if not sdir.is_dir() or sdir.name.startswith("."):
                continue
            sid = sdir.name
            tid = re.sub(r"__s\d{3}$", "", sid)
            perf_id = track_to_perf.get(tid)
            if perf_id is None:
                band, dt, s_slug = parse_date_and_song_from_track_id(tid)
                rec = _register_perf(
                    band=band,
                    show_date=dt,
                    venue="Local Slice Archive",
                    song=s_slug.replace("_", " ").title(),
                    track_id=tid,
                    mix_paths=[],
                )
                perf_id = rec.performance_id
            rec = records[perf_id]
            seen = seen_slice_ids_per_perf.setdefault(perf_id, set())
            if sid in seen:
                # Duplicate slice copy (e.g. stageA_prep and stageA_plus_prep sharing a slice)
                continue
            seen.add(sid)

            qa_entry = qa_by_slice.get(sid)
            need_fp = fingerprint_pilot_only is None or perf_id in fingerprint_pilot_only
            stem_fp = compute_stem_dir_fingerprint(sdir) if need_fp else {}
            if qa_entry is not None:
                manifest_rel, qd = qa_entry
                s48_start = int(qd["start_sample"])
                s48_end = int(qd["end_sample"])
                bucket = str(qd.get("bucket", default_bucket))
                unresolved = False
                if stem_fp:
                    actual_len = int(stem_fp.get("frames_48k", 0))
                    offset_ok = abs(actual_len - (s48_end - s48_start)) <= 2
                else:
                    offset_ok = True
                prov = {
                    "qa_manifest": manifest_rel,
                    "bucket": bucket,
                    "energy_state": qd.get("energy_state"),
                    "coherence_score": qd.get("coherence_score"),
                    "leakage_dbfs": qd.get("leakage_dbfs"),
                    "worst_5s_start_sec": qd.get("worst_5s_start_sec"),
                    "vocal_rms_dbfs": qd.get("vocal_rms_dbfs"),
                    "music_rms_dbfs": qd.get("music_rms_dbfs"),
                }
            else:
                s48_start = 0
                s48_end = int(stem_fp.get("frames_48k", 0))
                bucket = default_bucket
                unresolved = True
                offset_ok = False
                prov = {"qa_manifest": None, "bucket": bucket}

            orig_start = s48k_to_orig(s48_start, rec.orig_sr)
            orig_end = s48k_to_orig(s48_end, rec.orig_sr)
            bleed_flag = (
                bucket in ("yellow", "red") or float(prov.get("coherence_score") or 0.0) >= 0.24
            )
            rec.slice_stems.append(
                ContiguousStemSource(
                    source_id=sid,
                    performance_id=perf_id,
                    track_id=tid,
                    kind="slice_stems",
                    stem_dir=str(sdir.relative_to(root)),
                    orig_sr=rec.orig_sr,
                    start_sample_48k=s48_start,
                    end_sample_48k=s48_end,
                    orig_start_sample=orig_start,
                    orig_end_sample=orig_end,
                    duration_sec=round((s48_end - s48_start) / float(TARGET_SR_48K), 3),
                    qa_bucket=bucket,
                    qa_provenance=prov,
                    shard_path=shards_by_slice.get(sid),
                    offset_verified=offset_ok,
                    unresolved_offset_flag=unresolved or not offset_ok,
                    parity_ok=bool(stem_fp.get("parity_ok", True)),
                    bleed_flag=bleed_flag,
                    fingerprint=stem_fp,
                )
            )

    # 7. Record dropped QA slices (red or unexported yellow) so M1/M2 gap reasons are known
    for sid, (manifest_rel, qd) in qa_by_slice.items():
        tid = str(qd.get("track_id") or re.sub(r"__s\d{3}$", "", sid))
        perf_id = track_to_perf.get(tid)
        if perf_id is None:
            continue
        seen = seen_slice_ids_per_perf.get(perf_id, set())
        if sid not in seen:
            records[perf_id].dropped_qa_slices.append(
                {
                    "slice_id": sid,
                    "qa_manifest": manifest_rel,
                    "bucket": qd.get("bucket"),
                    "start_sample_48k": int(qd["start_sample"]),
                    "end_sample_48k": int(qd["end_sample"]),
                    "coherence_score": qd.get("coherence_score"),
                    "leakage_dbfs": qd.get("leakage_dbfs"),
                }
            )

    # 8. Sort slices chronologically, compute missing intervals & pilot mix fingerprints
    role_notes = {
        "goose__2026-04-10__elmeg_the_wise": "Cotter '26 96 kHz long multi-stage build -> peak",
        "goose__2026-06-24__thatch": (
            "Cotter '26 96 kHz syncopated funk -> space + red/yellow difficult bleed source"
        ),
        "spafford__2026-12-06__shelter_in_place": (
            "Spafford '26 48 kHz multi-feel jam + full-track unsliced 6-stem ground truth"
        ),
        "spafford__2025-03-19__pursuit_of_trance": (
            "Spafford '25 44.1 kHz long steady trance/pocket vamp"
        ),
        "goose__2023-03-24__echo_of_a_rose": (
            "Ben-era '23 48 kHz driving rock -> Type-II sustained comparable-level feel shifts"
        ),
        "goose__2022-01-29__a_fifth_of_beethoven": (
            "Ben-era '22 5-piece aux-percussion disco-funk + full-track 6-stem ground truth"
        ),
    }
    for perf_id, rec in records.items():
        rec.slice_stems.sort(key=lambda s: s.orig_start_sample)
        rec.pilot_role_note = role_notes.get(perf_id, "")
        covered = [
            (s.orig_start_sample, s.orig_end_sample)
            for s in rec.slice_stems
            if not s.unresolved_offset_flag
        ]
        rec.missing_intervals_orig, rec.stem_coverage_ratio = _compute_missing_intervals(
            rec.orig_total_samples, covered
        )
        need_fp = fingerprint_pilot_only is None or perf_id in fingerprint_pilot_only
        if need_fp and rec.authoritative_mix_path is not None:
            mp = root / rec.authoritative_mix_path
            if mp.is_file():
                rec.mix_fingerprint = compute_audio_fingerprint(mp)

    return records
