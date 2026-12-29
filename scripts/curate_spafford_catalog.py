#!/usr/bin/env python3
"""Read-only, politely cached Bandcamp catalog curator for Spafford live soundboards.

Fetches album and track metadata from `spaffordmusic.bandcamp.com`, caches everything
locally under `data/spafford_curation/catalog_cache.json`, flags non-4-piece outliers
(guest sit-ins, saxophone/horns, reunion/dual-keys, guitar fill-ins), and outputs:
  1. Ranked `$9.99` full shows & official live compilations (diversity-aware greedy cover)
  2. Ranked `$1.50` cherry-picked mega-jams (song- and venue-diversified)
  3. Pure instrumental / soundcheck jam gems
  4. Spafford Song Jam Guide (average & max jam lengths across the catalog)
  5. Pre-allocated holdout split blueprint (unseen titles + unseen dates)
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import logging
import os
import re
import statistics
import time
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

BANDCAMP_BASE = "https://spaffordmusic.bandcamp.com"
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) mrt3-spafford-curator/1.0"

ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff]")
DATE_MDY_RE = re.compile(r"(?<!\d)(\d{1,2})[-/](\d{1,2})[-/](\d{2})(?!\d)")
DATE_YMD_RE = re.compile(r"(?<!\d)(20\d{2})[-/](\d{1,2})[-/](\d{1,2})(?!\d)")

STUDIO_SLUGS = frozenset(
    {
        "/album/cat-shop",
        "/album/for-amusement-only",
        "/album/the-gaff-tapes",
    }
)
LIVE_COMPILATION_HINTS = (
    "live, vol",
    "live: vol",
    "flight of fall",
    "live from the pound",
    "live at the drive-in",
    "live in reno",
    "live in montana",
    "live in nashville",
    "live : march",
)
FILLER_TRACK_PATTERNS = (
    re.compile(r"^crowd\b", re.I),
    re.compile(r"^banter\b", re.I),
    re.compile(r"^tuning\b", re.I),
    re.compile(r"^intro\b", re.I),
    re.compile(r"^set\s*break\b", re.I),
    re.compile(r"^encore\s*break\b", re.I),
    re.compile(r"^applause\b", re.I),
    re.compile(r"^outro\b", re.I),
)
INSTRUMENTAL_GEM_PATTERNS = (
    re.compile(r"\bsoundcheck\b", re.I),
    re.compile(r"\bjam\b", re.I),
    re.compile(r"\bdouble\s+time\b", re.I),
    re.compile(r"\bthe\s+reprise\b", re.I),
    re.compile(r"\bstratus\b", re.I),
    re.compile(r"\bcantaloupe\s+island\b", re.I),
    re.compile(r"\bimprov\b", re.I),
    re.compile(r"\bdarkness\s+singularity\b", re.I),
)

FUSION_MELODIC_SONGS = frozenset(
    {
        "comfortable",
        "shelter in place",
        "windmill",
        "broken wing",
        "gold glittered hat",
        "fake the fate",
        "stratus",
        "cantaloupe island",
        "the reprise",
        "soundcheck jam",
        "in the eyes of thieves",
        "galisteo way",
        "hollywood",
        "ain't that wrong",
        "the remedy",
        "duncan's uncle",
        "plush",
        "walls",
        "anyone",
        "enjoy the silence",
        "money for nothing",
        "dream jam",
        "red's jam",
        "ginger stardust",
        "war of man",
    }
)

TRANCE_FUNK_SONGS = frozenset(
    {
        "pursuit of trance",
        "pursuit of madness",
        "todd's tots",
        "funkadelic",
        "spunkadelic",
        "the postman",
        "neutrino",
        "electric taco stand",
        "dirtbath",
        "mind's unchained",
        "gotta save fred",
        "motel 6",
        "weasel",
        "double time",
        "soggy froggy",
        "night after night",
        "slip and squander",
        "back in l.a.",
        "the other one",
        "america",
        "bee jam",
        "darkness singularity",
        "peaches",
        "tainted love",
    }
)

OUTLIER_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "guest_sit_in",
        re.compile(
            r"\b(?:feat\.|featuring|sit[- ]in|sat in|special guest|guest musician|w/\s+[A-Z])",
            re.I,
        ),
    ),
    (
        "sax_or_horns",
        re.compile(r"\b(?:sax|saxophone|horns?|trumpet|trombone|flute)\b", re.I),
    ),
    (
        "dual_keys_or_reunion",
        re.compile(r"\b(?:red\s+johnson|dual\s+keys|double\s+drums|two\s+drummers|reunion)\b", re.I),
    ),
    (
        "guitar_fill_in",
        re.compile(r"\b(?:gantzer|fill[- ]in|filling\s+in)\b", re.I),
    ),
)


@dataclass(frozen=True)
class TrackEntry:
    album_url: str
    album_title: str
    show_date: str | None  # YYYY-MM-DD or None for compilations
    venue: str
    release_type: str  # "nightly_sbd" | "live_compilation" | "studio"
    track_num: int
    title: str
    canonical_song: str
    duration_sec: float
    track_url: str
    is_filler: bool
    is_instrumental_gem: bool
    outlier_flags: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["outlier_flags"] = list(self.outlier_flags)
        return d


@dataclass(frozen=True)
class AlbumRecord:
    page_url: str
    full_url: str
    title: str
    show_date: str | None
    venue: str
    release_type: str
    price_usd: float
    release_date_raw: str
    about: str
    credits: str
    outlier_flags: tuple[str, ...]
    tracks: tuple[TrackEntry, ...]

    @property
    def total_music_min(self) -> float:
        return sum(t.duration_sec for t in self.tracks if not t.is_filler) / 60.0

    def long_jam_min(self, min_jam_min: float = 10.0) -> float:
        floor_sec = min_jam_min * 60.0
        return (
            sum(t.duration_sec for t in self.tracks if not t.is_filler and t.duration_sec >= floor_sec)
            / 60.0
        )

    def long_jam_tracks(self, min_jam_min: float = 10.0) -> list[TrackEntry]:
        floor_sec = min_jam_min * 60.0
        return [t for t in self.tracks if not t.is_filler and t.duration_sec >= floor_sec]

    def to_dict(self) -> dict[str, object]:
        return {
            "page_url": self.page_url,
            "full_url": self.full_url,
            "title": self.title,
            "show_date": self.show_date,
            "venue": self.venue,
            "release_type": self.release_type,
            "price_usd": self.price_usd,
            "release_date_raw": self.release_date_raw,
            "about": self.about,
            "credits": self.credits,
            "outlier_flags": list(self.outlier_flags),
            "tracks": [t.to_dict() for t in self.tracks],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> AlbumRecord:
        tracks = tuple(
            TrackEntry(
                album_url=str(t["album_url"]),
                album_title=str(t["album_title"]),
                show_date=t.get("show_date") if t.get("show_date") else None,
                venue=str(t["venue"]),
                release_type=str(t["release_type"]),
                track_num=int(t["track_num"]),
                title=str(t["title"]),
                canonical_song=str(t["canonical_song"]),
                duration_sec=float(t["duration_sec"]),
                track_url=str(t["track_url"]),
                is_filler=bool(t["is_filler"]),
                is_instrumental_gem=bool(t["is_instrumental_gem"]),
                outlier_flags=tuple(str(x) for x in (t.get("outlier_flags") or ())),
            )
            for t in (raw.get("tracks") or [])  # type: ignore[union-attr]
        )
        return cls(
            page_url=str(raw["page_url"]),
            full_url=str(raw["full_url"]),
            title=str(raw["title"]),
            show_date=raw.get("show_date") if raw.get("show_date") else None,
            venue=str(raw["venue"]),
            release_type=str(raw["release_type"]),
            price_usd=float(raw["price_usd"]),
            release_date_raw=str(raw.get("release_date_raw") or ""),
            about=str(raw.get("about") or ""),
            credits=str(raw.get("credits") or ""),
            outlier_flags=tuple(str(x) for x in (raw.get("outlier_flags") or ())),
            tracks=tracks,
        )


def clean_bandcamp_text(text: str) -> str:
    """Strip zero-width spaces, HTML entities, and excessive whitespace."""
    s = html.unescape(text or "")
    s = ZERO_WIDTH_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_show_date_and_venue(title: str, page_url: str = "") -> tuple[str | None, str]:
    """Extract canonical YYYY-MM-DD show date and venue string from a Bandcamp release title."""
    cleaned = clean_bandcamp_text(title)
    show_date: str | None = None

    m_ymd = DATE_YMD_RE.search(cleaned)
    if m_ymd:
        y, mo, d = int(m_ymd.group(1)), int(m_ymd.group(2)), int(m_ymd.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            show_date = f"{y:04d}-{mo:02d}-{d:02d}"
    else:
        m_mdy = DATE_MDY_RE.search(cleaned) or DATE_MDY_RE.search(page_url)
        if m_mdy:
            mo, d, y2 = int(m_mdy.group(1)), int(m_mdy.group(2)), int(m_mdy.group(3))
            if 1 <= mo <= 12 and 1 <= d <= 31:
                show_date = f"20{y2:02d}-{mo:02d}-{d:02d}"

    # Extract venue from "Live at <Venue> | MM-DD-YY | City, ST"
    parts = [p.strip() for p in cleaned.split("|") if p.strip()]
    if parts:
        venue = re.sub(r"^Live\s+at\s+", "", parts[0], flags=re.I).strip()
        if DATE_MDY_RE.fullmatch(venue) and len(parts) >= 2:
            venue = parts[1]
    else:
        venue = cleaned
    return show_date, venue or cleaned


def classify_release_type(title: str, page_url: str, show_date: str | None) -> str:
    low_url = page_url.lower().rstrip("/")
    low_title = clean_bandcamp_text(title).lower()
    if low_url in STUDIO_SLUGS:
        return "studio"
    if any(h in low_title for h in LIVE_COMPILATION_HINTS):
        return "live_compilation"
    if show_date is not None:
        return "nightly_sbd"
    if "live" in low_title:
        return "live_compilation"
    return "studio"


def canonicalize_song_title(title: str) -> str:
    """Normalize live track title (strip date/vol suffixes like '(Live, Vol. 5, 6/13/25)')."""
    s = clean_bandcamp_text(title)
    s = re.sub(r"\s*\(Live[^)]*\)", "", s, flags=re.I)
    s = re.sub(r"\s*\[[^\]]*\]", "", s)
    s = re.sub(r"\s*[-–—>]+$", "", s)
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def is_filler_track(title: str) -> bool:
    s = clean_bandcamp_text(title)
    return any(pat.search(s) for pat in FILLER_TRACK_PATTERNS)


def is_instrumental_gem(title: str) -> bool:
    s = clean_bandcamp_text(title)
    return any(pat.search(s) for pat in INSTRUMENTAL_GEM_PATTERNS)


def detect_outlier_flags(*texts: str) -> tuple[str, ...]:
    hay = "\n".join(clean_bandcamp_text(t) for t in texts if t)
    flags: list[str] = []
    for name, pat in OUTLIER_RULES:
        if pat.search(hay):
            flags.append(name)
    return tuple(flags)


def parse_music_catalog_html(page_html: str) -> list[tuple[str, str]]:
    """Extract all (page_url, clean_title) entries from Bandcamp /music HTML + data-client-items."""
    seen: set[str] = set()
    entries: list[tuple[str, str]] = []

    initial = re.findall(
        r'href="(/album/[^"]+)"[^>]*>.*?<p class="title">\s*(.*?)\s*</p>',
        page_html,
        flags=re.S,
    )
    for href, raw_title in initial:
        clean_title = clean_bandcamp_text(re.sub(r"<[^>]+>", "", raw_title))
        if href not in seen:
            seen.add(href)
            entries.append((href, clean_title))

    m = re.search(r'data-client-items="([^"]+)"', page_html)
    if m:
        extra = json.loads(html.unescape(m.group(1)))
        for item in extra:
            href = str(item.get("page_url") or "")
            if not href.startswith("/album/"):
                continue
            clean_title = clean_bandcamp_text(str(item.get("title") or ""))
            if href not in seen:
                seen.add(href)
                entries.append((href, clean_title))

    return entries


def parse_album_html(page_url: str, album_html: str) -> AlbumRecord:
    """Parse Bandcamp album page HTML into an AlbumRecord."""
    mtr = re.search(r'data-tralbum="([^"]+)"', album_html)
    if not mtr:
        raise ValueError(f"Missing data-tralbum payload on {page_url}")
    tr = json.loads(html.unescape(mtr.group(1)))
    cur = tr.get("current") or {}

    title = clean_bandcamp_text(str(cur.get("title") or page_url))
    about = clean_bandcamp_text(str(cur.get("about") or ""))
    credits = clean_bandcamp_text(str(cur.get("credits") or ""))
    price = float(cur.get("minimum_price") or 0.0)
    rel_date = str(cur.get("release_date") or "")

    show_date, venue = parse_show_date_and_venue(title, page_url)
    rel_type = classify_release_type(title, page_url, show_date)
    album_flags = detect_outlier_flags(title, about, credits)
    full_url = f"{BANDCAMP_BASE}{page_url}" if page_url.startswith("/") else page_url

    tracks: list[TrackEntry] = []
    for idx, t in enumerate(tr.get("trackinfo") or [], start=1):
        t_title = clean_bandcamp_text(str(t.get("title") or f"Track {idx}"))
        dur = float(t.get("duration") or 0.0)
        t_num = int(t.get("track_num") or idx)
        t_link = str(t.get("title_link") or "")
        t_url = f"{BANDCAMP_BASE}{t_link}" if t_link.startswith("/") else full_url
        t_flags = tuple(sorted(set(album_flags) | set(detect_outlier_flags(t_title))))
        tracks.append(
            TrackEntry(
                album_url=full_url,
                album_title=title,
                show_date=show_date,
                venue=venue,
                release_type=rel_type,
                track_num=t_num,
                title=t_title,
                canonical_song=canonicalize_song_title(t_title),
                duration_sec=round(dur, 2),
                track_url=t_url,
                is_filler=is_filler_track(t_title),
                is_instrumental_gem=is_instrumental_gem(t_title),
                outlier_flags=t_flags,
            )
        )

    return AlbumRecord(
        page_url=page_url,
        full_url=full_url,
        title=title,
        show_date=show_date,
        venue=venue,
        release_type=rel_type,
        price_usd=price,
        release_date_raw=rel_date,
        about=about,
        credits=credits,
        outlier_flags=album_flags,
        tracks=tuple(tracks),
    )


def default_http_fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read().decode("utf-8", errors="replace")


def load_cache(cache_path: Path) -> dict[str, AlbumRecord]:
    if not cache_path.is_file():
        return {}
    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    albums_raw = raw.get("albums", {}) if isinstance(raw, dict) else {}
    return {url: AlbumRecord.from_dict(rec) for url, rec in albums_raw.items()}


def save_cache(cache_path: Path, albums: dict[str, AlbumRecord]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_utc": datetime.now(UTC).isoformat(),
        "album_count": len(albums),
        "albums": {k: v.to_dict() for k, v in sorted(albums.items())},
    }
    tmp = cache_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, cache_path)


def sync_catalog(
    cache_path: Path,
    *,
    since_date: str | None = "2024-09-01",
    include_compilations: bool = True,
    delay_sec: float = 0.25,
    max_albums: int | None = None,
    offline: bool = False,
    refresh_cache: bool = False,
    fetcher: Callable[[str], str] = default_http_fetch,
) -> list[AlbumRecord]:
    """Fetch & cache Spafford Bandcamp album records matching the target date window."""
    cached = {} if refresh_cache else load_cache(cache_path)

    if offline:
        records = list(cached.values())
    else:
        music_html = fetcher(f"{BANDCAMP_BASE}/music")
        entries = parse_music_catalog_html(music_html)
        selected: list[tuple[str, str]] = []
        for page_url, title in entries:
            show_date, _venue = parse_show_date_and_venue(title, page_url)
            rel_type = classify_release_type(title, page_url, show_date)
            if rel_type == "studio":
                continue
            if rel_type == "live_compilation":
                if not include_compilations:
                    continue
                # Keep modern Shon+Cory compilations (Live Vol 4, Live Vol 5, Flight of Fall)
                # when filtering since 2024-09-01; keep all compilations when since_date is None.
                low_t = title.lower()
                if since_date is not None and since_date >= "2024-09-01":
                    if not any(k in low_t for k in ("vol. 4", "vol. 5", "vol 4", "vol 5", "flight of fall")):
                        continue
            elif since_date is not None:
                if show_date is None or show_date < since_date:
                    continue
            selected.append((page_url, title))

        if max_albums is not None:
            selected = selected[:max_albums]

        fetched_new = 0
        records = []
        for idx, (page_url, title) in enumerate(selected, start=1):
            if page_url in cached and not refresh_cache:
                records.append(cached[page_url])
                continue
            if fetched_new > 0 and delay_sec > 0:
                time.sleep(delay_sec)
            full_url = f"{BANDCAMP_BASE}{page_url}" if page_url.startswith("/") else page_url
            try:
                alb_html = fetcher(full_url)
                rec = parse_album_html(page_url, alb_html)
                cached[page_url] = rec
                records.append(rec)
                fetched_new += 1
                if fetched_new % 20 == 0 or idx == len(selected):
                    logger.info(
                        "Fetched %d/%d releases (%d new this run)...",
                        idx,
                        len(selected),
                        fetched_new,
                    )
                    save_cache(cache_path, cached)
            except Exception as exc:
                logger.warning("Failed to parse %s (%s): %s", page_url, title, exc)

        if fetched_new > 0 or not cache_path.exists():
            save_cache(cache_path, cached)

    # Apply same date/type filter uniformly (important for --offline runs)
    filtered: list[AlbumRecord] = []
    for rec in records:
        if rec.release_type == "studio":
            continue
        if rec.release_type == "live_compilation":
            if not include_compilations:
                continue
            if since_date is not None and since_date >= "2024-09-01":
                low_t = rec.title.lower()
                if not any(k in low_t for k in ("vol. 4", "vol. 5", "vol 4", "vol 5", "flight of fall")):
                    continue
        elif since_date is not None:
            if rec.show_date is None or rec.show_date < since_date:
                continue
        filtered.append(rec)

    filtered.sort(key=lambda r: (r.show_date or "9999-99-99", r.title), reverse=True)
    return filtered


def rank_shows_greedy(
    albums: Sequence[AlbumRecord],
    *,
    min_jam_min: float = 10.0,
    target_hours: float = 12.0,
    allow_outliers: bool = False,
) -> list[dict[str, object]]:
    """Diversity-aware greedy ranker for $9.99 full shows & live compilations."""
    pool = [
        a
        for a in albums
        if a.release_type in {"nightly_sbd", "live_compilation"}
        and (allow_outliers or not a.outlier_flags)
        and a.long_jam_min(min_jam_min) > 0.0
    ]
    covered_songs: set[str] = set()
    remaining = list(pool)
    ranked: list[dict[str, object]] = []
    cum_jam_min = 0.0

    while remaining:
        best_idx = -1
        best_score = -1.0
        best_meta: dict[str, object] = {}

        for i, alb in enumerate(remaining):
            jams = alb.long_jam_tracks(min_jam_min)
            jam_min = sum(t.duration_sec for t in jams) / 60.0
            tot_min = max(alb.total_music_min, 1e-6)
            density = min(1.0, jam_min / tot_min)
            songs = {t.canonical_song.lower() for t in jams}
            new_songs = songs - covered_songs
            new_ratio = len(new_songs) / max(len(songs), 1)
            price = alb.price_usd if alb.price_usd > 0 else 9.99

            # Marginal score balancing raw long-jam duration, jam density, song novelty, and price
            score = (jam_min * (0.40 + 0.60 * new_ratio) * (0.50 + 0.50 * density)) / price
            if score > best_score:
                best_score = score
                best_idx = i
                best_meta = {
                    "album": alb,
                    "jam_min": round(jam_min, 2),
                    "total_music_min": round(tot_min, 2),
                    "jam_density_pct": round(100.0 * density, 1),
                    "long_jam_count": len(jams),
                    "unique_songs": len(songs),
                    "new_songs_added": len(new_songs),
                    "price_usd": round(price, 2),
                    "dollars_per_jam_hr": round(price / max(jam_min / 60.0, 1e-6), 2),
                    "score": round(score, 3),
                }

        if best_idx < 0:
            break
        chosen = remaining.pop(best_idx)
        for t in chosen.long_jam_tracks(min_jam_min):
            covered_songs.add(t.canonical_song.lower())
        cum_jam_min += float(best_meta["jam_min"])
        best_meta["cumulative_jam_hrs"] = round(cum_jam_min / 60.0, 2)
        best_meta["within_target_budget"] = (cum_jam_min / 60.0) <= (target_hours + 2.5)
        ranked.append(best_meta)

    return ranked


def rank_single_tracks(
    albums: Sequence[AlbumRecord],
    *,
    min_single_min: float = 18.0,
    max_per_song: int = 2,
    single_price_usd: float = 1.50,
    allow_outliers: bool = False,
) -> list[dict[str, object]]:
    """Select song- and venue-diversified $1.50 mega-jam singles."""
    floor_sec = min_single_min * 60.0
    candidates: list[TrackEntry] = []
    for alb in albums:
        if alb.release_type == "studio":
            continue
        for t in alb.tracks:
            if t.is_filler or t.duration_sec < floor_sec:
                continue
            if not allow_outliers and t.outlier_flags:
                continue
            candidates.append(t)

    # Sort longest first, preferring nightly SBD over compilations on ties, newest date next
    candidates.sort(
        key=lambda t: (
            t.duration_sec,
            1 if t.release_type == "nightly_sbd" else 0,
            t.show_date or "",
        ),
        reverse=True,
    )

    song_counts: dict[str, int] = defaultdict(int)
    venue_counts: dict[str, int] = defaultdict(int)
    picked: list[dict[str, object]] = []
    cum_min = 0.0

    # Two-pass selection: first pass caps venue repeats to <= 2 for acoustic diversity
    deferred: list[TrackEntry] = []
    for t in candidates:
        sk = t.canonical_song.lower()
        vk = t.venue.lower()
        if song_counts[sk] >= max_per_song:
            continue
        if venue_counts[vk] >= 2:
            deferred.append(t)
            continue
        song_counts[sk] += 1
        venue_counts[vk] += 1
        dur_min = t.duration_sec / 60.0
        cum_min += dur_min
        picked.append(
            {
                "track": t,
                "duration_min": round(dur_min, 2),
                "price_usd": single_price_usd,
                "dollars_per_jam_hr": round(single_price_usd / max(dur_min / 60.0, 1e-6), 2),
                "cumulative_jam_hrs": round(cum_min / 60.0, 2),
            }
        )

    for t in deferred:
        sk = t.canonical_song.lower()
        if song_counts[sk] >= max_per_song:
            continue
        song_counts[sk] += 1
        dur_min = t.duration_sec / 60.0
        cum_min += dur_min
        picked.append(
            {
                "track": t,
                "duration_min": round(dur_min, 2),
                "price_usd": single_price_usd,
                "dollars_per_jam_hr": round(single_price_usd / max(dur_min / 60.0, 1e-6), 2),
                "cumulative_jam_hrs": round(cum_min / 60.0, 2),
            }
        )

    return picked


def build_song_jam_guide(albums: Sequence[AlbumRecord]) -> list[dict[str, object]]:
    """Aggregate songs by play count, average duration, max duration, and longest take URL."""
    by_song: dict[str, list[TrackEntry]] = defaultdict(list)
    for alb in albums:
        if alb.release_type == "studio":
            continue
        for t in alb.tracks:
            if t.is_filler or t.duration_sec < 60.0:
                continue
            by_song[t.canonical_song].append(t)

    rows: list[dict[str, object]] = []
    for song, takes in by_song.items():
        durs = [t.duration_sec / 60.0 for t in takes]
        best = max(takes, key=lambda x: x.duration_sec)
        rows.append(
            {
                "song": song,
                "plays": len(takes),
                "avg_min": round(float(statistics.mean(durs)), 1),
                "median_min": round(float(statistics.median(durs)), 1),
                "max_min": round(max(durs), 1),
                "total_min": round(sum(durs), 1),
                "long_takes_15m": sum(1 for d in durs if d >= 15.0),
                "best_date": best.show_date or best.album_title,
                "best_venue": best.venue,
                "best_url": best.track_url,
            }
        )
    rows.sort(key=lambda r: (r["long_takes_15m"], r["avg_min"], r["plays"]), reverse=True)
    return rows


def recommend_holdout_blueprint(
    ranked_shows: Sequence[dict[str, object]],
    *,
    num_shows_in_v1: int = 6,
    min_jam_min: float = 10.0,
) -> dict[str, list[dict[str, object]]]:
    """Suggest 3 unseen-title holdouts + 2 unseen-date holdouts across top V1 shows."""
    top_albums: list[AlbumRecord] = [r["album"] for r in ranked_shows[:num_shows_in_v1]]  # type: ignore[misc]
    song_tracks: dict[str, list[TrackEntry]] = defaultdict(list)
    for alb in top_albums:
        for t in alb.long_jam_tracks(min_jam_min):
            song_tracks[t.canonical_song].append(t)

    unseen_titles: list[dict[str, object]] = []
    unseen_dates: list[dict[str, object]] = []

    # Songs appearing once in the top V1 bundle make clean Holdout A (unseen titles)
    singles = [
        takes[0]
        for takes in song_tracks.values()
        if len(takes) == 1 and 12.0 * 60.0 <= takes[0].duration_sec <= 26.0 * 60.0
    ]
    singles.sort(key=lambda t: t.duration_sec, reverse=True)
    used_albums: set[str] = set()
    for t in singles:
        if len(unseen_titles) >= 3:
            break
        if t.album_url in used_albums and len(singles) > 3:
            continue
        used_albums.add(t.album_url)
        unseen_titles.append(
            {
                "song": t.canonical_song,
                "duration_min": round(t.duration_sec / 60.0, 1),
                "show_date": t.show_date or t.album_title,
                "venue": t.venue,
                "url": t.track_url,
            }
        )

    # Songs appearing >= 2 times make clean Holdout B (seen title, unseen date)
    multis = [takes for takes in song_tracks.values() if len(takes) >= 2]
    multis.sort(key=lambda ts: max(t.duration_sec for t in ts), reverse=True)
    for takes in multis:
        if len(unseen_dates) >= 2:
            break
        pick = sorted(takes, key=lambda t: t.duration_sec)[len(takes) // 2]
        unseen_dates.append(
            {
                "song": pick.canonical_song,
                "duration_min": round(pick.duration_sec / 60.0, 1),
                "show_date": pick.show_date or pick.album_title,
                "venue": pick.venue,
                "url": pick.track_url,
            }
        )

    return {"holdout_a_unseen_titles": unseen_titles, "holdout_b_seen_titles_unseen_dates": unseen_dates}


def write_curation_outputs(
    out_dir: Path,
    albums: Sequence[AlbumRecord],
    ranked_shows: Sequence[dict[str, object]],
    ranked_singles: Sequence[dict[str, object]],
    jam_guide: Sequence[dict[str, object]],
    *,
    since_date: str | None,
    min_jam_min: float,
    min_single_min: float,
    target_hours: float,
) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    shows_csv = out_dir / "shows_ranked.csv"
    tracks_csv = out_dir / "tracks_ranked.csv"
    report_md = out_dir / "spafford_curation_report.md"

    with shows_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "rank",
                "show_date",
                "title",
                "venue",
                "release_type",
                "price_usd",
                "long_jam_count",
                "jam_min",
                "total_music_min",
                "jam_density_pct",
                "new_songs_added",
                "dollars_per_jam_hr",
                "cumulative_jam_hrs",
                "score",
                "url",
            ]
        )
        for idx, row in enumerate(ranked_shows, start=1):
            alb: AlbumRecord = row["album"]  # type: ignore[assignment]
            writer.writerow(
                [
                    idx,
                    alb.show_date or "",
                    alb.title,
                    alb.venue,
                    alb.release_type,
                    row["price_usd"],
                    row["long_jam_count"],
                    row["jam_min"],
                    row["total_music_min"],
                    row["jam_density_pct"],
                    row["new_songs_added"],
                    row["dollars_per_jam_hr"],
                    row["cumulative_jam_hrs"],
                    row["score"],
                    alb.full_url,
                ]
            )

    with tracks_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "rank",
                "show_date",
                "song",
                "title",
                "duration_min",
                "venue",
                "release_type",
                "price_usd",
                "dollars_per_jam_hr",
                "cumulative_jam_hrs",
                "is_instrumental_gem",
                "url",
            ]
        )
        for idx, row in enumerate(ranked_singles, start=1):
            t: TrackEntry = row["track"]  # type: ignore[assignment]
            writer.writerow(
                [
                    idx,
                    t.show_date or "",
                    t.canonical_song,
                    t.title,
                    row["duration_min"],
                    t.venue,
                    t.release_type,
                    row["price_usd"],
                    row["dollars_per_jam_hr"],
                    row["cumulative_jam_hrs"],
                    t.is_instrumental_gem,
                    t.track_url,
                ]
            )

    flagged = [a for a in albums if a.outlier_flags]
    inst_gems = sorted(
        [
            t
            for a in albums
            if not a.outlier_flags and a.release_type != "studio"
            for t in a.tracks
            if t.is_instrumental_gem and not t.is_filler and t.duration_sec >= 12.0 * 60.0
        ],
        key=lambda t: t.duration_sec,
        reverse=True,
    )
    holdouts = recommend_holdout_blueprint(ranked_shows, num_shows_in_v1=6, min_jam_min=min_jam_min)

    lines: list[str] = [
        "# Spafford Bandcamp Soundboard Curation Report",
        "",
        f"- **Generated (UTC):** {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- **Window:** `{since_date or 'all dates'}` onward (pure 4-piece Moss / Gordon / Schechtman / Tkachyk era + modern live compilations)",
        f"- **Releases Scanned:** {len(albums)} total ({len(albums) - len(flagged)} clean 4-piece, {len(flagged)} flagged with guest/sax/outlier notes)",
        f"- **Target V1 Raw Jam Budget:** ~{target_hours:.0f} raw jam hours (yielding ~8–10 curated vocal-free hours)",
        "",
        "---",
        "",
        f"## Option A — Top `$9.99` Full Shows & Live Compilations (Diversity-Ranked, `>= {min_jam_min:.0f}m` Jams)",
        "",
        "| Rank | Date / Release | Type | Price | Long Jams | Jam Min | Density | New Songs | $/Jam-Hr | Cum Hrs | Link |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for idx, row in enumerate(ranked_shows[:15], start=1):
        alb: AlbumRecord = row["album"]  # type: ignore[assignment]
        label = f"{alb.show_date} · {alb.venue}" if alb.show_date else alb.title
        lines.append(
            f"| {idx} | {label} | `{alb.release_type}` | ${row['price_usd']:.2f} | "
            f"{row['long_jam_count']} | {row['jam_min']:.1f}m | {row['jam_density_pct']:.0f}% | "
            f"+{row['new_songs_added']} | ${row['dollars_per_jam_hr']:.2f} | "
            f"{row['cumulative_jam_hrs']:.2f}h | [Bandcamp]({alb.full_url}) |"
        )

    lines.extend(["", "### Long-Jam Breakdown for Top 8 Full Releases", ""])
    for idx, row in enumerate(ranked_shows[:8], start=1):
        alb = row["album"]  # type: ignore[assignment]
        jams = alb.long_jam_tracks(min_jam_min)
        jam_str = ", ".join(f"{t.canonical_song} ({t.duration_sec / 60:.1f}m)" for t in jams)
        lines.append(f"{idx}. **{alb.title}** (`${row['price_usd']:.2f}`, {row['jam_min']:.1f}m jams): {jam_str}")

    lines.extend(
        [
            "",
            "---",
            "",
            f"## Option B — Top `$1.50` Cherry-Picked Mega-Jams (`>= {min_single_min:.0f}m`, Max 2/Song)",
            "",
            "| Rank | Date | Song | Len | Venue | Type | $/Jam-Hr | Cum Hrs | Link |",
            "|---:|---|---|---:|---|---|---:|---:|---|",
        ]
    )
    for idx, row in enumerate(ranked_singles[:35], start=1):
        t: TrackEntry = row["track"]  # type: ignore[assignment]
        d_str = t.show_date or t.album_title
        lines.append(
            f"| {idx} | {d_str} | {t.canonical_song} | {row['duration_min']:.1f}m | "
            f"{t.venue} | `{t.release_type}` | ${row['dollars_per_jam_hr']:.2f} | "
            f"{row['cumulative_jam_hrs']:.2f}h | [Track]({t.track_url}) |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Pure Instrumental / Soundcheck Gems (`>= 12m`, Zero Outlier Flags)",
            "",
            "| Date / Release | Track | Length | Venue | Link |",
            "|---|---|---:|---|---|",
        ]
    )
    for t in inst_gems[:20]:
        lines.append(
            f"| {t.show_date or t.album_title} | {t.title} | {t.duration_sec / 60:.1f}m | "
            f"{t.venue} | [Track]({t.track_url}) |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Spafford Jam Guide (Top 30 Jam Vehicles in Scanned Catalog)",
            "",
            "| Song | Plays | Avg Len | Median | Max Len | >=15m Takes | Longest Version |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in jam_guide[:30]:
        lines.append(
            f"| {row['song']} | {row['plays']} | {row['avg_min']:.1f}m | "
            f"{row['median_min']:.1f}m | {row['max_min']:.1f}m | {row['long_takes_15m']} | "
            f"[{row['best_date']} ({row['best_venue']})]({row['best_url']}) |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Recommended Holdout Blueprint (For Top 6 V1 Releases)",
            "",
            "**Holdout A (Unseen Titles — zero takes in training):**",
        ]
    )
    for h in holdouts["holdout_a_unseen_titles"]:
        lines.append(f"- `{h['song']}` ({h['duration_min']}m, {h['show_date']} · {h['venue']}) — {h['url']}")
    lines.extend(["", "**Holdout B (Seen Titles, Unseen Dates):**"])
    for h in holdouts["holdout_b_seen_titles_unseen_dates"]:
        lines.append(f"- `{h['song']}` ({h['duration_min']}m, {h['show_date']} · {h['venue']}) — {h['url']}")

    if flagged:
        lines.extend(["", "---", "", f"## Flagged Releases Excluded from Clean 4-Piece Rankings ({len(flagged)})", ""])
        for alb in flagged[:25]:
            lines.append(f"- **{alb.title}** (`{', '.join(alb.outlier_flags)}`) — {alb.full_url}")

    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_md, shows_csv, tracks_csv


def classify_vibe_tags(track: TrackEntry) -> list[str]:
    """Assign musical vibe tags (fusion_melodic, instrumental, trance_funk, monster_30m)."""
    low = track.canonical_song.lower()
    tags: list[str] = []
    if low in FUSION_MELODIC_SONGS or "soundcheck" in low:
        tags.append("fusion_melodic")
    if track.is_instrumental_gem:
        tags.append("instrumental")
    if low in TRANCE_FUNK_SONGS:
        tags.append("trance_funk")
    if track.duration_sec >= 1800.0:
        tags.append("monster_30m")
    if (track.show_date or "").startswith("2026-"):
        tags.append("y2026")
    return tags


def _track_priority_reason(track: TrackEntry, tags: Sequence[str], take_num: int) -> str:
    dur_min = track.duration_sec / 60.0
    parts: list[str] = []
    if dur_min >= 45.0:
        parts.append(f"{dur_min:.0f}m one-song set")
    elif dur_min >= 30.0:
        parts.append(f"{dur_min:.0f}m epic jam")
    elif dur_min >= 20.0:
        parts.append(f"{dur_min:.0f}m deep jam")
    else:
        parts.append(f"{dur_min:.0f}m jam")

    if "soundcheck" in track.canonical_song.lower():
        parts.append("zero-crowd soundcheck improv")
    elif "instrumental" in tags and "fusion_melodic" in tags:
        parts.append("pure instrumental fusion/melodic")
    elif "instrumental" in tags:
        parts.append("pure instrumental (max vocal-free yield)")
    elif "fusion_melodic" in tags:
        parts.append("lush fusion / Rhodes melodic vehicle")
    elif "trance_funk" in tags:
        parts.append("tight trance / funk pocket")

    if take_num == 1:
        parts.append("top take of song")
    elif take_num == 2:
        parts.append("2nd take")
    else:
        parts.append(f"take #{take_num}")
    return " · ".join(parts)


def prioritize_tracks_for_listening(
    albums: Sequence[AlbumRecord],
    *,
    min_track_min: float = 12.0,
    max_tracks: int = 300,
    single_price_usd: float = 1.50,
    allow_outliers: bool = False,
) -> list[dict[str, object]]:
    """Build a long, musically prioritized, song- & venue-diversified listening/shopping list.

    Balances jam duration ($/jam-hr), fusion/melodic + pure-instrumental preference,
    recency (2026/2025), and greedy song/venue diversity damping so the top of the list
    stays varied rather than repeating one song 10 times in a row.
    """
    floor_sec = min_track_min * 60.0
    pool: list[TrackEntry] = []
    seen_urls: set[str] = set()
    for alb in albums:
        if alb.release_type == "studio":
            continue
        for t in alb.tracks:
            if t.is_filler or t.duration_sec < floor_sec:
                continue
            if not allow_outliers and t.outlier_flags:
                continue
            if t.track_url in seen_urls:
                continue
            seen_urls.add(t.track_url)
            pool.append(t)

    # Pre-compute base score per track independent of repeat damping
    base_items: list[tuple[float, list[str], TrackEntry]] = []
    for t in pool:
        tags = classify_vibe_tags(t)
        dur_min = t.duration_sec / 60.0
        # Diminishing marginal bonus past 40m so 56-62m monsters stay #1-3 without burying 24m gems
        dur_val = min(dur_min, 40.0) + max(0.0, dur_min - 40.0) * 0.35
        mult = 1.0
        if "fusion_melodic" in tags:
            mult *= 1.24
        if "instrumental" in tags:
            mult *= 1.18
        if "trance_funk" in tags and "fusion_melodic" not in tags:
            mult *= 1.08
        if (t.show_date or "").startswith("2026-"):
            mult *= 1.08
        elif (t.show_date or "").startswith("2025-"):
            mult *= 1.04
        if "soundcheck" in t.canonical_song.lower():
            mult *= 1.25
        elif t.release_type == "live_compilation":
            mult *= 0.94
        base_items.append((dur_val * mult, tags, t))

    song_counts: dict[str, int] = defaultdict(int)
    venue_counts: dict[str, int] = defaultdict(int)
    remaining = list(base_items)
    ordered: list[dict[str, object]] = []

    song_damp = (1.0, 0.62, 0.40, 0.28, 0.20)
    venue_damp = (1.0, 0.90, 0.80, 0.72)

    limit = min(max_tracks, len(remaining))
    for rank in range(1, limit + 1):
        best_idx = -1
        best_eff = -1.0
        for i, (base_sc, _tags, t) in enumerate(remaining):
            sc = song_counts[t.canonical_song.lower()]
            vc = venue_counts[t.venue.lower()]
            sd = song_damp[min(sc, len(song_damp) - 1)]
            vd = venue_damp[min(vc, len(venue_damp) - 1)]
            eff = base_sc * sd * vd
            if eff > best_eff:
                best_eff = eff
                best_idx = i
        if best_idx < 0:
            break
        base_sc, tags, t = remaining.pop(best_idx)
        sk = t.canonical_song.lower()
        vk = t.venue.lower()
        song_counts[sk] += 1
        venue_counts[vk] += 1
        take_num = song_counts[sk]
        dur_min = t.duration_sec / 60.0
        ordered.append(
            {
                "rank": rank,
                "song": t.canonical_song,
                "title": t.title,
                "date": t.show_date or t.album_title,
                "venue": t.venue,
                "album_title": t.album_title,
                "album_url": t.album_url,
                "release_type": t.release_type,
                "duration_min": round(dur_min, 1),
                "price_usd": single_price_usd,
                "dollars_per_jam_hr": round(single_price_usd / max(dur_min / 60.0, 1e-6), 2),
                "priority_score": round(best_eff, 2),
                "tags": tags,
                "why": _track_priority_reason(t, tags, take_num),
                "url": t.track_url,
            }
        )

    return ordered


def build_shopping_html(
    out_dir: Path,
    prioritized_tracks: Sequence[dict[str, object]],
    ranked_shows: Sequence[dict[str, object]],
    *,
    since_date: str | None = "2024-09-01",
    default_budget_usd: float = 45.0,
    default_target_hours: float = 12.0,
    min_jam_min: float = 10.0,
) -> Path:
    """Write a zero-dependency interactive HTML listening & budget-capped shopping page."""
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "spafford_shopper.html"

    shows_payload: list[dict[str, object]] = []
    for idx, row in enumerate(ranked_shows[:60], start=1):
        alb: AlbumRecord = row["album"]  # type: ignore[assignment]
        jams = alb.long_jam_tracks(min_jam_min)
        shows_payload.append(
            {
                "rank": idx,
                "date": alb.show_date or alb.title,
                "title": alb.title,
                "venue": alb.venue,
                "release_type": alb.release_type,
                "price_usd": row["price_usd"],
                "jam_min": row["jam_min"],
                "total_music_min": row["total_music_min"],
                "jam_density_pct": row["jam_density_pct"],
                "long_jam_count": row["long_jam_count"],
                "new_songs_added": row["new_songs_added"],
                "dollars_per_jam_hr": row["dollars_per_jam_hr"],
                "url": alb.full_url,
                "jams": [
                    {
                        "song": t.canonical_song,
                        "duration_min": round(t.duration_sec / 60.0, 1),
                        "url": t.track_url,
                        "tags": classify_vibe_tags(t),
                    }
                    for t in jams
                ],
            }
        )

    data_blob = json.dumps(
        {
            "generated_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "since_date": since_date or "all",
            "default_budget_usd": default_budget_usd,
            "default_target_hours": default_target_hours,
            "tracks": list(prioritized_tracks),
            "shows": shows_payload,
        }
    ).replace("</", "<\\/")

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Spafford Soundboard Shopper &amp; Listening Guide — MRT3</title>
<style>
  :root {{
    --bg: #0f1117;
    --panel: #171b24;
    --panel2: #1e2430;
    --border: #2a3242;
    --text: #e6ebf5;
    --muted: #94a0b8;
    --accent: #63b3ed;
    --green: #48bb78;
    --amber: #ecc94b;
    --red: #f56565;
    --purple: #b794f4;
    --teal: #4fd1c5;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }}
  .sticky-bar {{
    position: sticky;
    top: 0;
    z-index: 50;
    background: rgba(15, 17, 23, 0.96);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 12px 20px;
  }}
  .top-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 10px;
  }}
  h1 {{
    margin: 0;
    font-size: 18px;
    font-weight: 700;
    letter-spacing: -0.01em;
  }}
  .subtitle {{
    font-size: 12px;
    color: var(--muted);
  }}
  .budget-controls {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    font-size: 13px;
  }}
  .budget-controls label {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    color: var(--muted);
  }}
  .budget-controls input[type="number"] {{
    width: 72px;
    background: var(--panel2);
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 13px;
    font-weight: 600;
  }}
  .meters {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 10px;
  }}
  .meter-card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
  }}
  .meter-head {{
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    color: var(--muted);
    margin-bottom: 4px;
  }}
  .meter-val {{
    font-size: 15px;
    font-weight: 700;
    color: var(--text);
  }}
  .bar-bg {{
    height: 6px;
    background: #252c3b;
    border-radius: 99px;
    overflow: hidden;
    margin-top: 4px;
  }}
  .bar-fill {{
    height: 100%;
    width: 0%;
    background: var(--green);
    transition: width 0.2s ease, background 0.2s ease;
  }}
  .container {{
    max-width: 1320px;
    margin: 0 auto;
    padding: 16px 20px 60px;
  }}
  .tabs {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 14px;
  }}
  .tab-group {{
    display: inline-flex;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 3px;
    gap: 4px;
  }}
  .tab-btn {{
    background: transparent;
    border: none;
    color: var(--muted);
    padding: 7px 14px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }}
  .tab-btn.active {{
    background: var(--accent);
    color: #0b1018;
  }}
  .action-group {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .btn {{
    background: var(--panel2);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 6px 11px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    text-decoration: none;
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }}
  .btn:hover {{ border-color: var(--accent); }}
  .btn-primary {{
    background: #234e70;
    border-color: var(--accent);
    color: #e6f4ff;
  }}
  .btn-pick.active {{
    background: #22543d;
    border-color: var(--green);
    color: #c6f6d5;
  }}
  .btn-bought.active {{
    background: #2c5282;
    border-color: var(--accent);
    color: #bee3f8;
  }}
  .btn-skip.active {{
    background: #4a2328;
    border-color: var(--red);
    color: #fed7d7;
  }}
  .filters {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
    margin-bottom: 14px;
  }}
  .pill {{
    background: var(--panel2);
    border: 1px solid var(--border);
    color: var(--muted);
    border-radius: 999px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }}
  .pill.active {{
    background: #2b3b55;
    border-color: var(--accent);
    color: var(--text);
  }}
  .filters input[type="search"], .filters select {{
    background: var(--panel2);
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 13px;
  }}
  .filters input[type="search"] {{ min-width: 210px; flex: 1; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    font-size: 13px;
  }}
  thead th {{
    text-align: left;
    padding: 9px 10px;
    background: var(--panel2);
    color: var(--muted);
    font-weight: 600;
    font-size: 12px;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }}
  tbody td {{
    padding: 9px 10px;
    border-bottom: 1px solid #222938;
    vertical-align: middle;
  }}
  tbody tr:hover {{ background: #1c222e; }}
  tbody tr.row-picked {{ background: rgba(72, 187, 120, 0.08); }}
  tbody tr.row-bought {{ background: rgba(99, 179, 237, 0.11); }}
  tbody tr.row-skipped {{ opacity: 0.42; }}
  .rank-col {{
    font-weight: 700;
    color: var(--muted);
    width: 42px;
  }}
  .song-title {{
    font-weight: 700;
    font-size: 14px;
    color: var(--text);
  }}
  .why-line {{
    font-size: 11.5px;
    color: var(--muted);
    margin-top: 2px;
  }}
  .badges {{
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    margin-top: 4px;
  }}
  .badge {{
    display: inline-block;
    font-size: 10.5px;
    font-weight: 600;
    padding: 1px 6px;
    border-radius: 999px;
    border: 1px solid transparent;
  }}
  .b-fusion {{ background: rgba(183, 148, 244, 0.16); color: #d6bcfa; border-color: rgba(183, 148, 244, 0.35); }}
  .b-inst {{ background: rgba(79, 209, 197, 0.15); color: #81e6d9; border-color: rgba(79, 209, 197, 0.35); }}
  .b-funk {{ background: rgba(236, 201, 75, 0.14); color: #faf089; border-color: rgba(236, 201, 75, 0.35); }}
  .b-monster {{ background: rgba(245, 101, 101, 0.16); color: #feb2b2; border-color: rgba(245, 101, 101, 0.35); }}
  .b-2026 {{ background: rgba(99, 179, 237, 0.14); color: #90cdf4; border-color: rgba(99, 179, 237, 0.35); }}
  .actions-cell {{
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    justify-content: flex-end;
    white-space: nowrap;
  }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .show-jams {{
    margin-top: 6px;
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }}
  .jam-chip {{
    font-size: 11.5px;
    background: var(--panel2);
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 6px;
    padding: 2px 7px;
    text-decoration: none;
  }}
  .jam-chip:hover {{ border-color: var(--accent); }}
  .toast {{
    position: fixed;
    bottom: 18px;
    right: 18px;
    background: #1f2937;
    border: 1px solid var(--accent);
    color: var(--text);
    padding: 10px 14px;
    border-radius: 8px;
    font-size: 13px;
    display: none;
    z-index: 100;
  }}
</style>
</head>
<body>
<div class="sticky-bar">
  <div class="top-row">
    <div>
      <h1>Spafford Soundboard Shopper &amp; Listening Guide</h1>
      <div class="subtitle" id="meta-line"></div>
    </div>
    <div class="budget-controls">
      <label>Budget Cap ($) <input type="number" id="budget-cap" min="1" step="5" /></label>
      <label>Target Raw Hrs <input type="number" id="hours-cap" min="1" step="1" /></label>
    </div>
  </div>
  <div class="meters">
    <div class="meter-card">
      <div class="meter-head"><span>Selected Spend</span><span id="m-items">0 items</span></div>
      <div class="meter-val" id="m-spend">$0.00 / $45.00</div>
      <div class="bar-bg"><div class="bar-fill" id="b-spend"></div></div>
    </div>
    <div class="meter-card">
      <div class="meter-head"><span>Raw Jam Hours</span><span id="m-curated">~0.0h vocal-free</span></div>
      <div class="meter-val" id="m-hours">0.00h / 12.0h</div>
      <div class="bar-bg"><div class="bar-fill" id="b-hours"></div></div>
    </div>
    <div class="meter-card">
      <div class="meter-head"><span>Diversity</span><span id="m-rate">$0.00 / jam-hr</span></div>
      <div class="meter-val" id="m-div">0 songs · 0 venues</div>
      <div class="bar-bg"><div class="bar-fill" id="b-div" style="background: var(--accent);"></div></div>
    </div>
    <div class="meter-card">
      <div class="meter-head"><span>Bought Owned</span><span id="m-bought-hrs">0.00h owned</span></div>
      <div class="meter-val" id="m-bought">0 bought</div>
      <div class="bar-bg"><div class="bar-fill" id="b-bought" style="background: var(--purple);"></div></div>
    </div>
  </div>
</div>

<div class="container">
  <div class="tabs">
    <div class="tab-group">
      <button class="tab-btn active" id="tab-tracks">Prioritized $1.50 Songs (<span id="cnt-tracks">0</span>)</button>
      <button class="tab-btn" id="tab-shows">Top $9.99 Full Shows (<span id="cnt-shows">0</span>)</button>
    </div>
    <div class="action-group">
      <button class="btn btn-primary" id="btn-autofill">Auto-Fill Top Picks to Budget</button>
      <button class="btn" id="btn-copy-links">Copy Picked Links</button>
      <button class="btn" id="btn-export-md">Export Shopping List (.md)</button>
      <button class="btn" id="btn-clear">Reset Picks</button>
    </div>
  </div>

  <div class="filters" id="track-filters">
    <button class="pill active" data-vibe="all">All Vibes</button>
    <button class="pill" data-vibe="fusion_melodic">Fusion / Melodic</button>
    <button class="pill" data-vibe="instrumental">Pure Instrumental</button>
    <button class="pill" data-vibe="trance_funk">Trance / Funk</button>
    <button class="pill" data-vibe="monster_30m">30m+ Monsters</button>
    <button class="pill" data-vibe="y2026">2026 Only</button>
    <select id="status-filter">
      <option value="all">All Statuses</option>
      <option value="unreviewed">Unreviewed Only</option>
      <option value="selected">Picked + Bought</option>
      <option value="picked">Picked (Cart)</option>
      <option value="bought">Bought</option>
      <option value="skipped">Skipped</option>
    </select>
    <select id="min-len-filter">
      <option value="12">Len &ge; 12m</option>
      <option value="18">Len &ge; 18m</option>
      <option value="22">Len &ge; 22m</option>
      <option value="28">Len &ge; 28m</option>
    </select>
    <select id="sort-select">
      <option value="priority">Sort: Smart Priority</option>
      <option value="longest">Sort: Longest First (Best $/hr)</option>
      <option value="newest">Sort: Newest First</option>
      <option value="song">Sort: Song A-Z</option>
    </select>
    <input type="search" id="search-box" placeholder="Search song, venue, date..." />
  </div>

  <div id="view-tracks">
    <table>
      <thead>
        <tr>
          <th>#</th>
          <th>Song &amp; Vibe</th>
          <th>Date</th>
          <th>Venue</th>
          <th class="num">Len</th>
          <th class="num">$/Hr</th>
          <th style="text-align:right;">Listen / Cart</th>
        </tr>
      </thead>
      <tbody id="tracks-tbody"></tbody>
    </table>
  </div>

  <div id="view-shows" style="display:none;">
    <table>
      <thead>
        <tr>
          <th>#</th>
          <th>Show &amp; Long Jams (&ge; 10m)</th>
          <th class="num">Price</th>
          <th class="num">Jam Min</th>
          <th class="num">Density</th>
          <th class="num">$/Hr</th>
          <th style="text-align:right;">Listen / Cart</th>
        </tr>
      </thead>
      <tbody id="shows-tbody"></tbody>
    </table>
  </div>
</div>

<div class="toast" id="toast"></div>

<script>
const DATA = {data_blob};
const STORAGE_KEY = "mrt3_spafford_shopper_v1";

let state = {{
  budgetCap: DATA.default_budget_usd,
  hoursCap: DATA.default_target_hours,
  trackStatus: {{}},  // url -> "picked" | "bought" | "skipped"
  showStatus: {{}},   // url -> "picked" | "bought" | "skipped"
}};

try {{
  const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
  if (saved && typeof saved === "object") {{
    state = {{ ...state, ...saved }};
  }}
}} catch (_) {{}}

let activeTab = "tracks";
let activeVibe = "all";

function saveState() {{
  try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); }} catch (_) {{}}
}}

function showToast(msg) {{
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => {{ el.style.display = "none"; }}, 2400);
}}

function esc(s) {{
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}}

function renderBadges(tags) {{
  const map = {{
    fusion_melodic: ['b-fusion', 'Fusion / Melodic'],
    instrumental: ['b-inst', 'Pure Instrumental'],
    trance_funk: ['b-funk', 'Trance / Funk'],
    monster_30m: ['b-monster', '30m+ Monster'],
    y2026: ['b-2026', '2026'],
  }};
  return (tags || [])
    .filter(t => map[t])
    .map(t => `<span class="badge ${{map[t][0]}}">${{map[t][1]}}</span>`)
    .join("");
}}

function updateMeters() {{
  let spend = 0;
  let totalMin = 0;
  let items = 0;
  let boughtCount = 0;
  let boughtMin = 0;
  const songs = new Set();
  const venues = new Set();
  const selectedShowUrls = new Set();

  for (const sh of DATA.shows) {{
    const st = state.showStatus[sh.url];
    if (st === "picked" || st === "bought") {{
      selectedShowUrls.add(sh.url);
      spend += Number(sh.price_usd || 9.99);
      totalMin += Number(sh.jam_min || 0);
      items += 1;
      venues.add(sh.venue);
      for (const j of (sh.jams || [])) songs.add(j.song.toLowerCase());
      if (st === "bought") {{
        boughtCount += 1;
        boughtMin += Number(sh.jam_min || 0);
      }}
    }}
  }}

  for (const tr of DATA.tracks) {{
    const st = state.trackStatus[tr.url];
    if (st === "picked" || st === "bought") {{
      // Avoid double-counting if user already picked the full parent show
      if (selectedShowUrls.has(tr.album_url)) continue;
      spend += Number(tr.price_usd || 1.50);
      totalMin += Number(tr.duration_min || 0);
      items += 1;
      songs.add(tr.song.toLowerCase());
      venues.add(tr.venue);
      if (st === "bought") {{
        boughtCount += 1;
        boughtMin += Number(tr.duration_min || 0);
      }}
    }}
  }}

  const hrs = totalMin / 60.0;
  const curHrs = hrs * 0.75;
  const bCap = Math.max(1, Number(state.budgetCap) || 45);
  const hCap = Math.max(1, Number(state.hoursCap) || 12);

  document.getElementById("m-items").textContent = `${{items}} selected`;
  document.getElementById("m-spend").textContent = `$${{spend.toFixed(2)}} / $${{bCap.toFixed(2)}}`;
  const spendPct = Math.min(100, (spend / bCap) * 100);
  const bSpend = document.getElementById("b-spend");
  bSpend.style.width = `${{spendPct}}%`;
  bSpend.style.background = spend > bCap ? "var(--red)" : (spend > bCap * 0.85 ? "var(--amber)" : "var(--green)");

  document.getElementById("m-hours").textContent = `${{hrs.toFixed(2)}}h / ${{hCap.toFixed(1)}}h`;
  document.getElementById("m-curated").textContent = `~${{curHrs.toFixed(1)}}h vocal-free`;
  document.getElementById("b-hours").style.width = `${{Math.min(100, (hrs / hCap) * 100)}}%`;

  document.getElementById("m-div").textContent = `${{songs.size}} songs · ${{venues.size}} venues`;
  const rate = hrs > 0 ? (spend / hrs) : 0;
  document.getElementById("m-rate").textContent = `$${{rate.toFixed(2)}} / jam-hr`;
  document.getElementById("b-div").style.width = `${{Math.min(100, (songs.size / 20) * 100)}}%`;

  document.getElementById("m-bought").textContent = `${{boughtCount}} owned`;
  document.getElementById("m-bought-hrs").textContent = `${{(boughtMin / 60.0).toFixed(2)}}h owned`;
  document.getElementById("b-bought").style.width = `${{Math.min(100, (boughtMin / 60.0 / hCap) * 100)}}%`;
}}

function setTrackStatus(url, target) {{
  if (state.trackStatus[url] === target) {{
    delete state.trackStatus[url];
  }} else {{
    state.trackStatus[url] = target;
  }}
  saveState();
  renderTracks();
  updateMeters();
}}

function setShowStatus(url, target) {{
  if (state.showStatus[url] === target) {{
    delete state.showStatus[url];
  }} else {{
    state.showStatus[url] = target;
  }}
  saveState();
  renderShows();
  updateMeters();
}}

function getFilteredTracks() {{
  const statusF = document.getElementById("status-filter").value;
  const minLen = Number(document.getElementById("min-len-filter").value) || 0;
  const q = document.getElementById("search-box").value.trim().toLowerCase();
  const sortMode = document.getElementById("sort-select").value;

  let list = DATA.tracks.filter(t => {{
    if (t.duration_min < minLen) return false;
    if (activeVibe !== "all" && !(t.tags || []).includes(activeVibe)) return false;
    const st = state.trackStatus[t.url] || "unreviewed";
    if (statusF === "unreviewed" && st !== "unreviewed") return false;
    if (statusF === "selected" && st !== "picked" && st !== "bought") return false;
    if (statusF === "picked" && st !== "picked") return false;
    if (statusF === "bought" && st !== "bought") return false;
    if (statusF === "skipped" && st !== "skipped") return false;
    if (q) {{
      const hay = `${{t.song}} ${{t.title}} ${{t.venue}} ${{t.date}} ${{t.why}}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});

  if (sortMode === "longest") list.sort((a, b) => b.duration_min - a.duration_min);
  else if (sortMode === "newest") list.sort((a, b) => String(b.date).localeCompare(String(a.date)));
  else if (sortMode === "song") list.sort((a, b) => a.song.localeCompare(b.song) || b.duration_min - a.duration_min);
  else list.sort((a, b) => a.rank - b.rank);
  return list;
}}

function renderTracks() {{
  const tbody = document.getElementById("tracks-tbody");
  const list = getFilteredTracks();
  const rows = list.map(t => {{
    const st = state.trackStatus[t.url] || "";
    const rowCls = st ? `row-${{st}}` : "";
    return `<tr class="${{rowCls}}">
      <td class="rank-col">${{t.rank}}</td>
      <td>
        <div class="song-title">${{esc(t.song)}}</div>
        <div class="why-line">${{esc(t.why)}}</div>
        <div class="badges">${{renderBadges(t.tags)}}</div>
      </td>
      <td style="white-space:nowrap;">${{esc(t.date)}}</td>
      <td>${{esc(t.venue)}}</td>
      <td class="num"><strong>${{t.duration_min.toFixed(1)}}m</strong></td>
      <td class="num">$${{t.dollars_per_jam_hr.toFixed(2)}}</td>
      <td>
        <div class="actions-cell">
          <a class="btn btn-primary" href="${{esc(t.url)}}" target="_blank" rel="noopener">Listen / Buy &#8599;</a>
          <button class="btn btn-pick ${{st === 'picked' ? 'active' : ''}}" data-act="pick-track" data-url="${{esc(t.url)}}">+ Pick ($1.50)</button>
          <button class="btn btn-bought ${{st === 'bought' ? 'active' : ''}}" data-act="buy-track" data-url="${{esc(t.url)}}">Bought &#10003;</button>
          <button class="btn btn-skip ${{st === 'skipped' ? 'active' : ''}}" data-act="skip-track" data-url="${{esc(t.url)}}">Skip</button>
        </div>
      </td>
    </tr>`;
  }});
  tbody.innerHTML = rows.join("") || `<tr><td colspan="7" style="text-align:center;color:var(--muted);padding:24px;">No tracks match current filters.</td></tr>`;
}}

function renderShows() {{
  const tbody = document.getElementById("shows-tbody");
  const rows = DATA.shows.map(sh => {{
    const st = state.showStatus[sh.url] || "";
    const rowCls = st ? `row-${{st}}` : "";
    const chips = (sh.jams || []).map(j =>
      `<a class="jam-chip" href="${{esc(j.url)}}" target="_blank" rel="noopener">${{esc(j.song)}} (${{j.duration_min.toFixed(0)}}m)</a>`
    ).join("");
    return `<tr class="${{rowCls}}">
      <td class="rank-col">${{sh.rank}}</td>
      <td>
        <div class="song-title">${{esc(sh.title)}}</div>
        <div class="why-line">${{sh.long_jam_count}} long jams · +${{sh.new_songs_added}} new songs · ${{esc(sh.release_type)}}</div>
        <div class="show-jams">${{chips}}</div>
      </td>
      <td class="num"><strong>$${{Number(sh.price_usd).toFixed(2)}}</strong></td>
      <td class="num">${{Number(sh.jam_min).toFixed(1)}}m</td>
      <td class="num">${{Number(sh.jam_density_pct).toFixed(0)}}%</td>
      <td class="num">$${{Number(sh.dollars_per_jam_hr).toFixed(2)}}</td>
      <td>
        <div class="actions-cell">
          <a class="btn btn-primary" href="${{esc(sh.url)}}" target="_blank" rel="noopener">Bandcamp &#8599;</a>
          <button class="btn btn-pick ${{st === 'picked' ? 'active' : ''}}" data-act="pick-show" data-url="${{esc(sh.url)}}">+ Pick Show</button>
          <button class="btn btn-bought ${{st === 'bought' ? 'active' : ''}}" data-act="buy-show" data-url="${{esc(sh.url)}}">Bought &#10003;</button>
        </div>
      </td>
    </tr>`;
  }});
  tbody.innerHTML = rows.join("");
}}

function buildExportMarkdown() {{
  const pickedTracks = DATA.tracks.filter(t => state.trackStatus[t.url] === "picked" || state.trackStatus[t.url] === "bought");
  const pickedShows = DATA.shows.filter(s => state.showStatus[s.url] === "picked" || state.showStatus[s.url] === "bought");
  const lines = ["# Spafford Shopping List (MRT3)", ""];
  if (pickedShows.length) {{
    lines.push("## Full Shows", "");
    for (const s of pickedShows) {{
      const tag = state.showStatus[s.url] === "bought" ? "[x]" : "[ ]";
      lines.push(`- ${{tag}} **${{s.title}}** ($${{Number(s.price_usd).toFixed(2)}}, ${{Number(s.jam_min).toFixed(1)}}m jams) — ${{s.url}}`);
    }}
    lines.push("");
  }}
  if (pickedTracks.length) {{
    lines.push("## Single Tracks ($1.50)", "");
    for (const t of pickedTracks) {{
      const tag = state.trackStatus[t.url] === "bought" ? "[x]" : "[ ]";
      lines.push(`- ${{tag}} **${{t.song}}** (${{t.duration_min.toFixed(1)}}m, ${{t.date}} · ${{t.venue}}) — ${{t.url}}`);
    }}
    lines.push("");
  }}
  return lines.join("\\n");
}}

document.addEventListener("click", (e) => {{
  const btn = e.target.closest("[data-act]");
  if (btn) {{
    const act = btn.getAttribute("data-act");
    const url = btn.getAttribute("data-url");
    if (act === "pick-track") setTrackStatus(url, "picked");
    else if (act === "buy-track") setTrackStatus(url, "bought");
    else if (act === "skip-track") setTrackStatus(url, "skipped");
    else if (act === "pick-show") setShowStatus(url, "picked");
    else if (act === "buy-show") setShowStatus(url, "bought");
    return;
  }}
  const pill = e.target.closest(".pill[data-vibe]");
  if (pill) {{
    activeVibe = pill.getAttribute("data-vibe");
    document.querySelectorAll(".pill[data-vibe]").forEach(p => p.classList.toggle("active", p === pill));
    renderTracks();
  }}
}});

document.getElementById("tab-tracks").addEventListener("click", () => {{
  activeTab = "tracks";
  document.getElementById("tab-tracks").classList.add("active");
  document.getElementById("tab-shows").classList.remove("active");
  document.getElementById("view-tracks").style.display = "";
  document.getElementById("track-filters").style.display = "";
  document.getElementById("view-shows").style.display = "none";
}});
document.getElementById("tab-shows").addEventListener("click", () => {{
  activeTab = "shows";
  document.getElementById("tab-shows").classList.add("active");
  document.getElementById("tab-tracks").classList.remove("active");
  document.getElementById("view-tracks").style.display = "none";
  document.getElementById("track-filters").style.display = "none";
  document.getElementById("view-shows").style.display = "";
}});

for (const id of ["status-filter", "min-len-filter", "sort-select", "search-box"]) {{
  document.getElementById(id).addEventListener("input", renderTracks);
}}

document.getElementById("budget-cap").value = state.budgetCap;
document.getElementById("hours-cap").value = state.hoursCap;
document.getElementById("budget-cap").addEventListener("input", (e) => {{
  state.budgetCap = Number(e.target.value) || 45;
  saveState();
  updateMeters();
}});
document.getElementById("hours-cap").addEventListener("input", (e) => {{
  state.hoursCap = Number(e.target.value) || 12;
  saveState();
  updateMeters();
}});

document.getElementById("btn-autofill").addEventListener("click", () => {{
  const cap = Math.max(1.5, Number(state.budgetCap) || 45);
  let spent = 0;
  // Preserve already-bought items
  for (const t of DATA.tracks) {{
    if (state.trackStatus[t.url] === "bought") spent += Number(t.price_usd || 1.5);
    else if (state.trackStatus[t.url] === "picked") delete state.trackStatus[t.url];
  }}
  for (const s of DATA.shows) {{
    if (state.showStatus[s.url] === "bought") spent += Number(s.price_usd || 9.99);
    else if (state.showStatus[s.url] === "picked") delete state.showStatus[s.url];
  }}
  const visible = activeTab === "tracks" ? getFilteredTracks() : DATA.shows;
  let added = 0;
  for (const item of visible) {{
    const price = Number(item.price_usd || (activeTab === "tracks" ? 1.5 : 9.99));
    const map = activeTab === "tracks" ? state.trackStatus : state.showStatus;
    if (map[item.url] === "bought" || map[item.url] === "skipped") continue;
    if (spent + price > cap + 0.001) continue;
    map[item.url] = "picked";
    spent += price;
    added += 1;
  }}
  saveState();
  renderTracks();
  renderShows();
  updateMeters();
  showToast(`Auto-picked ${{added}} top items within $${{cap.toFixed(2)}} cap.`);
}});

document.getElementById("btn-copy-links").addEventListener("click", async () => {{
  const urls = [
    ...DATA.shows.filter(s => state.showStatus[s.url] === "picked").map(s => s.url),
    ...DATA.tracks.filter(t => state.trackStatus[t.url] === "picked").map(t => t.url),
  ];
  if (!urls.length) {{ showToast("No items picked in cart yet."); return; }}
  try {{
    await navigator.clipboard.writeText(urls.join("\\n"));
    showToast(`Copied ${{urls.length}} Bandcamp link(s) to clipboard!`);
  }} catch (_) {{
    showToast("Clipboard unavailable — use Export Shopping List (.md).");
  }}
}});

document.getElementById("btn-export-md").addEventListener("click", () => {{
  const md = buildExportMarkdown();
  const blob = new Blob([md], {{ type: "text/markdown;charset=utf-8" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "spafford_shopping_list.md";
  a.click();
  URL.revokeObjectURL(a.href);
  showToast("Downloaded spafford_shopping_list.md!");
}});

document.getElementById("btn-clear").addEventListener("click", () => {{
  state.trackStatus = {{}};
  state.showStatus = {{}};
  saveState();
  renderTracks();
  renderShows();
  updateMeters();
  showToast("Cleared all picks.");
}});

document.getElementById("meta-line").textContent =
  `Window: ${{DATA.since_date}} onward (pure 4-piece Moss/Gordon/Schechtman/Tkachyk) · ${{DATA.tracks.length}} prioritized jams & ${{DATA.shows.length}} full shows · Generated ${{DATA.generated_utc}}`;
document.getElementById("cnt-tracks").textContent = String(DATA.tracks.length);
document.getElementById("cnt-shows").textContent = String(DATA.shows.length);

renderTracks();
renderShows();
updateMeters();
</script>
</body>
</html>
"""
    html_path.write_text(page, encoding="utf-8")
    return html_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Crawl, cache, and rank Spafford's Bandcamp soundboards for MRT3 curation."
    )
    p.add_argument(
        "--since",
        type=str,
        default="2024-09-01",
        help="Include nightly shows on/after YYYY-MM-DD (default: 2024-09-01 current 4-piece era). Use 'all' for full catalog.",
    )
    p.add_argument("--no-compilations", action="store_true", help="Exclude Live Vol / Flight of Fall compilations.")
    p.add_argument("--min-jam-min", type=float, default=10.0, help="Min track minutes counted as a long jam in full shows.")
    p.add_argument("--min-single-min", type=float, default=18.0, help="Min track minutes for $1.50 single-track picks.")
    p.add_argument("--html-min-min", type=float, default=12.0, help="Min track minutes included in interactive shopper HTML.")
    p.add_argument("--html-max-tracks", type=int, default=300, help="Max prioritized tracks included in interactive shopper HTML.")
    p.add_argument("--budget-usd", type=float, default=45.0, help="Default dollar budget cap shown in interactive shopper HTML.")
    p.add_argument("--max-per-song", type=int, default=2, help="Max versions per song in $1.50 single-track picks.")
    p.add_argument("--target-hours", type=float, default=12.0, help="Target V1 raw jam hours.")
    p.add_argument("--delay-sec", type=float, default=0.25, help="Polite delay between Bandcamp HTTP fetches.")
    p.add_argument("--max-albums", type=int, default=None, help="Optional cap on albums fetched (for quick smoke runs).")
    p.add_argument("--out-dir", type=Path, default=Path("data/spafford_curation"))
    p.add_argument("--cache-path", type=Path, default=None)
    p.add_argument("--offline", action="store_true", help="Rank purely from cached JSON with zero HTTP requests.")
    p.add_argument("--refresh-cache", action="store_true", help="Ignore existing cache and re-fetch.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = build_parser().parse_args(argv)
    since = None if str(args.since).lower() == "all" else str(args.since)
    cache_path = args.cache_path or (args.out_dir / "catalog_cache.json")

    albums = sync_catalog(
        cache_path=cache_path,
        since_date=since,
        include_compilations=not args.no_compilations,
        delay_sec=args.delay_sec,
        max_albums=args.max_albums,
        offline=args.offline,
        refresh_cache=args.refresh_cache,
    )
    ranked_shows = rank_shows_greedy(
        albums,
        min_jam_min=args.min_jam_min,
        target_hours=args.target_hours,
    )
    ranked_singles = rank_single_tracks(
        albums,
        min_single_min=args.min_single_min,
        max_per_song=args.max_per_song,
    )
    jam_guide = build_song_jam_guide(albums)

    report_md, shows_csv, tracks_csv = write_curation_outputs(
        out_dir=args.out_dir,
        albums=albums,
        ranked_shows=ranked_shows,
        ranked_singles=ranked_singles,
        jam_guide=jam_guide,
        since_date=since,
        min_jam_min=args.min_jam_min,
        min_single_min=args.min_single_min,
        target_hours=args.target_hours,
    )
    prioritized_tracks = prioritize_tracks_for_listening(
        albums,
        min_track_min=args.html_min_min,
        max_tracks=args.html_max_tracks,
    )
    shopper_html = build_shopping_html(
        out_dir=args.out_dir,
        prioritized_tracks=prioritized_tracks,
        ranked_shows=ranked_shows,
        since_date=since,
        default_budget_usd=args.budget_usd,
        default_target_hours=args.target_hours,
        min_jam_min=args.min_jam_min,
    )

    print(
        f"Curated {len(albums)} releases -> {len(ranked_shows)} clean shows ranked, "
        f"{len(ranked_singles)} mega-jam singles (>={args.min_single_min:.0f}m), "
        f"{len(prioritized_tracks)} HTML shopper jams, {len(jam_guide)} unique songs."
    )
    print(f"Shopper UI: {shopper_html}")
    print(f"Report MD : {report_md}")
    print(f"Shows CSV : {shows_csv}")
    print(f"Tracks CSV: {tracks_csv}")
    print(f"Cache JSON: {cache_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
