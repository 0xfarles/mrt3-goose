"""Offline unit tests for the Spafford Bandcamp catalog curator (zero network calls)."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from curate_spafford_catalog import (  # noqa: E402
    build_shopping_html,
    build_song_jam_guide,
    canonicalize_song_title,
    detect_outlier_flags,
    parse_album_html,
    parse_music_catalog_html,
    parse_show_date_and_venue,
    prioritize_tracks_for_listening,
    rank_shows_greedy,
    rank_single_tracks,
    sync_catalog,
    write_curation_outputs,
)


def _make_album_html(
    title: str,
    tracks: list[tuple[str, float, str]],
    *,
    price: float = 9.99,
    about: str = "",
    credits: str = "",
) -> str:
    tr = {
        "current": {
            "title": title,
            "minimum_price": price,
            "release_date": "10 Dec 2026 00:00:00 GMT",
            "about": about,
            "credits": credits,
        },
        "trackinfo": [
            {"track_num": i, "title": t, "duration": d, "title_link": link}
            for i, (t, d, link) in enumerate(tracks, start=1)
        ],
    }
    encoded = html.escape(json.dumps(tr), quote=True)
    return f'<html><body><script data-tralbum="{encoded}"></script></body></html>'


def test_zero_width_space_and_date_venue_parsing() -> None:
    zw_title = "Live at Revolution Music Room | 01\u200b\u200b-26-\u200b25 | Little Rock, AR"
    show_date, venue = parse_show_date_and_venue(zw_title)
    assert show_date == "2025-01-26"
    assert venue == "Revolution Music Room"

    assert canonicalize_song_title("Broken Wing (Live, Vol. 4, 4/16/25)") == "Broken Wing"
    assert canonicalize_song_title("Todd\u2019s Tots") == "Todd's Tots"


def test_outlier_flag_detection() -> None:
    assert "sax_or_horns" in detect_outlier_flags("Legend w/ Cory on saxophone")
    assert "guest_sit_in" in detect_outlier_flags("Set 2 featuring special guest on guitar")
    assert "dual_keys_or_reunion" in detect_outlier_flags("NYE with Red Johnson on keys")
    assert "guitar_fill_in" in detect_outlier_flags("Mike Gantzer filling in for Brian")
    assert detect_outlier_flags("12/06/26 Peoria, IL Kenny's Westside - Shelter In Place") == ()


def test_sync_cache_roundtrip_diversity_ranking_and_report(tmp_path: Path) -> None:
    client_items = [
        {
            "page_url": "/album/live-at-park-west-12-05-26-chicago-il",
            "title": "Live at Park West | 12-05-26 | Chicago, IL",
        },
        {
            "page_url": "/album/live-at-marquee-theatre-12-31-24-tempe-az",
            "title": "Live at Marquee Theatre | 12\u200b-31-24 | Tempe, AZ",
        },
        {
            "page_url": "/album/cat-shop",
            "title": "Cat Shop",
        },
        {
            "page_url": "/album/live-vol-5",
            "title": "Live, Vol. 5",
        },
        {
            "page_url": "/album/live-at-old-show-01-06-23-crested-butte-co",
            "title": "Live at Public House | 01-06-23 | Crested Butte, CO",
        },
    ]
    music_html = (
        '<ol><li><a href="/album/live-at-kennys-westside-12-06-26-peoria-il">'
        '<p class="title">Live at Kenny\'s Westside | 12-06-26 | Peoria, IL</p></a></li></ol>'
        f'<div data-client-items="{html.escape(json.dumps(client_items), quote=True)}"></div>'
    )
    parsed_list = parse_music_catalog_html(music_html)
    assert len(parsed_list) == 6

    base = "https://spaffordmusic.bandcamp.com"
    pages = {
        f"{base}/music": music_html,
        f"{base}/album/live-at-kennys-westside-12-06-26-peoria-il": _make_album_html(
            "Live at Kenny's Westside | 12-06-26 | Peoria, IL",
            [
                ("Shelter In Place", 1103, "/track/shelter-in-place-47"),
                ("Todd's Tots", 1559, "/track/todds-tots-1"),
                ("Crowd", 49, "/track/crowd-1"),
                ("Stratus", 650, "/track/stratus-1"),
            ],
        ),
        f"{base}/album/live-at-park-west-12-05-26-chicago-il": _make_album_html(
            "Live at Park West | 12-05-26 | Chicago, IL",
            [
                ("Broken Wing", 1890, "/track/broken-wing-1"),
                ("Dirtbath", 1290, "/track/dirtbath-1"),
                ("Todd's Tots", 1200, "/track/todds-tots-2"),
            ],
        ),
        f"{base}/album/live-at-marquee-theatre-12-31-24-tempe-az": _make_album_html(
            "Live at Marquee Theatre | 12-31-24 | Tempe, AZ",
            [("Bee Jam", 1600, "/track/bee-jam-nye")],
            about="Special NYE reunion with Red Johnson sitting in on dual keys!",
        ),
        f"{base}/album/live-vol-5": _make_album_html(
            "Live, Vol. 5",
            [
                ("Windmill (Live, Vol. 5, 6/13/25)", 1812, "/track/windmill-v5"),
                ("Soundcheck Jam (Live, Vol. 5, 7/18/25)", 1404, "/track/soundcheck-v5"),
                ("Todd's Tots (Live, Vol. 5, 4/18/25)", 1100, "/track/todds-tots-v5"),
            ],
        ),
    }

    fetch_count = 0

    def _mock_fetch(url: str) -> str:
        nonlocal fetch_count
        fetch_count += 1
        return pages[url]

    cache_path = tmp_path / "catalog_cache.json"
    albums = sync_catalog(
        cache_path=cache_path,
        since_date="2024-09-01",
        delay_sec=0.0,
        fetcher=_mock_fetch,
    )
    # Should skip Cat Shop (studio) and 01-06-23 (pre-since), keeping 4 releases
    assert len(albums) == 4
    assert fetch_count == 5  # /music + 4 albums
    assert cache_path.is_file()

    def _fail_fetch(_u: str) -> str:
        raise AssertionError("Should not fetch in offline mode")

    # Offline mode reads cache with zero HTTP calls
    offline_albums = sync_catalog(
        cache_path=cache_path,
        since_date="2024-09-01",
        offline=True,
        fetcher=_fail_fetch,
    )
    assert len(offline_albums) == 4

    # NYE Red Johnson reunion show must be flagged and excluded from clean ranking
    ranked_shows = rank_shows_greedy(offline_albums, min_jam_min=10.0)
    assert len(ranked_shows) == 3
    assert all("marquee-theatre" not in r["album"].page_url for r in ranked_shows)

    # Single-track picks respect max_per_song=2 (3 versions of Todd's Tots -> only 2 picked)
    singles = rank_single_tracks(offline_albums, min_single_min=18.0, max_per_song=2)
    todd_picks = [s for s in singles if s["track"].canonical_song == "Todd's Tots"]
    assert len(todd_picks) == 2
    assert all("bee-jam-nye" not in s["track"].track_url for s in singles)

    # Verify report & CSV outputs write cleanly
    guide = build_song_jam_guide(offline_albums)
    assert any(g["song"] == "Todd's Tots" and g["plays"] == 3 for g in guide)
    md_path, shows_csv, tracks_csv = write_curation_outputs(
        out_dir=tmp_path / "out",
        albums=offline_albums,
        ranked_shows=ranked_shows,
        ranked_singles=singles,
        jam_guide=guide,
        since_date="2024-09-01",
        min_jam_min=10.0,
        min_single_min=18.0,
        target_hours=12.0,
    )
    assert md_path.is_file() and shows_csv.is_file() and tracks_csv.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "Soundcheck Jam" in md_text
    assert "Flagged Releases" in md_text
    assert "dual_keys_or_reunion" in md_text

    # Sanity check direct parse_album_html filler flagging
    kennys = parse_album_html(
        "/album/live-at-kennys-westside-12-06-26-peoria-il",
        pages["https://spaffordmusic.bandcamp.com/album/live-at-kennys-westside-12-06-26-peoria-il"],
    )
    assert any(t.title == "Crowd" and t.is_filler for t in kennys.tracks)
    assert any(t.title == "Stratus" and t.is_instrumental_gem for t in kennys.tracks)

    # Verify prioritized listening list + zero-dependency shopping HTML generation
    prioritized = prioritize_tracks_for_listening(offline_albums, min_track_min=10.0, max_tracks=20)
    assert len(prioritized) >= 5
    # Top items should exclude NYE reunion outlier and carry fusion/instrumental badges
    assert all("bee-jam-nye" not in p["url"] for p in prioritized)
    assert any("fusion_melodic" in p["tags"] for p in prioritized)
    assert any("instrumental" in p["tags"] for p in prioritized)

    shopper_html = build_shopping_html(
        out_dir=tmp_path / "out",
        prioritized_tracks=prioritized,
        ranked_shows=ranked_shows,
    )
    assert shopper_html.is_file()
    html_text = shopper_html.read_text(encoding="utf-8")
    assert "Spafford Soundboard Shopper" in html_text
    assert "Soundcheck Jam" in html_text
    assert "budget-cap" in html_text
