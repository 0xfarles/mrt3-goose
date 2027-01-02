"""Local HTTP server & dark-mode single-page UI for Goose 10-Second Audio Prompt Roulette."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import threading
import time
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources as importlib_resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

import numpy as np
import soundfile as sf

from mrt3_goose.audio import TARGET_SAMPLE_RATE, read_audio_stereo_48k, slugify_name, write_pcm_48k
from mrt3_goose.export.a2a_presets import (
    DEFAULT_PRESETS_DIR as DEFAULT_A2A_PRESETS_DIR,
)
from mrt3_goose.export.a2a_presets import (
    MUSICCOCA_CLIP_SEC,
    VALID_ROLES,
    LiveMusicCoCaEncoder,
    StyleEncoder,
    atomic_write_json,
    build_preset_payload,
    export_gain_ladder_from_slice,
    l2_normalize,
    prepare_musiccoca_10s_mono_16k,
    validate_preset_id,
    validate_tokens,
)
from mrt3_goose.prompts.bridge_client import (
    DEFAULT_A2A_BRIDGE_URL,
    PUSH_TIMEOUT_SEC,
    BridgeClient,
    default_http_get,
    tokens_match_prefix,
)
from mrt3_goose.prompts.index_store import PromptIndexStore
from mrt3_goose.prompts.morph import (
    DEFAULT_MORPH_SEC,
    DEFAULT_MORPH_STEPS,
    MORPH_SLOT_A_ID,
    MORPH_SLOT_B_ID,
    MorphController,
    build_slerp_morph_plan,
)
from mrt3_goose.prompts.window_scorer import (
    DEFAULT_WINDOW_SEC,
    SOURCE_DEMIXED_ACCOMP,
    render_snippet_48k,
    render_snippet_raw_48k,
)

logger = logging.getLogger(__name__)

LIVE_AUDITION_PRESET_ID = "roulette_live"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
_default_http_get = default_http_get
_INDEX_HTML = (
    importlib_resources.files("mrt3_goose.prompts.static")
    .joinpath("roulette.html")
    .read_text(encoding="utf-8")
)


def _encode_wav_bytes_48k(audio_48k_stereo: Any, subtype: str = "PCM_16") -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio_48k_stereo, TARGET_SAMPLE_RATE, format="WAV", subtype=subtype)
    return buf.getvalue()


def _format_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}m{s % 60:02d}s"


def _is_loopback_host(host_header: str) -> bool:
    h = host_header.strip().lower()
    if not h:
        return True
    if h.startswith("["):
        end = h.find("]")
        hostname = h[: end + 1] if end != -1 else h
    else:
        hostname = h.split(":", 1)[0]
    return hostname in _LOOPBACK_HOSTS


def _is_allowed_origin(origin_header: str) -> bool:
    if not origin_header or not origin_header.strip():
        return True
    parsed = urlparse(origin_header.strip())
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    return host in _LOOPBACK_HOSTS


def _list_saved_prompts(save_dir: Path) -> list[dict[str, Any]]:
    if not save_dir.exists():
        return []
    items: list[dict[str, Any]] = []
    for p in sorted(save_dir.glob("*.wav"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            info = sf.info(str(p))
            items.append(
                {
                    "filename": p.name,
                    "path": str(p.resolve()),
                    "duration_sec": round(float(info.duration), 2),
                    "sample_rate": int(info.samplerate),
                    "channels": int(info.channels),
                    "size_kb": round(p.stat().st_size / 1024.0, 1),
                }
            )
        except Exception:
            continue
    return items


def _build_safe_save_filename(
    *,
    show_date: str,
    song: str,
    vibe: str,
    start_sec: float,
    source_mode: str,
    custom_label: str = "",
) -> str:
    if custom_label.strip():
        stem = slugify_name(custom_label.strip())
    else:
        date_part = re.sub(r"[^0-9-]", "", show_date) or "goose"
        song_part = slugify_name(song)[:32]
        vibe_part = slugify_name(vibe)
        tag = "accomp" if source_mode == SOURCE_DEMIXED_ACCOMP else "mix"
        stem = f"{date_part}_{song_part}_{vibe_part}_{tag}_{_format_mmss(start_sec)}"
    return f"{stem}.wav"


def _build_safe_preset_id(
    *,
    show_date: str,
    song: str,
    vibe: str,
    start_sec: float,
    custom_label: str = "",
    unique_key: str = "",
) -> str:
    if custom_label.strip():
        base = slugify_name(custom_label.strip())
        preset_id = re.sub(r"[^a-zA-Z0-9_-]", "_", f"roulette_{base}")[:64].rstrip("_-")
        return validate_preset_id(preset_id)

    date_part = re.sub(r"[^0-9]", "", show_date)[-6:] or "jam"
    song_part = slugify_name(song)[:20]
    vibe_part = slugify_name(vibe)[:8]
    short_hash = hashlib.sha1(
        (unique_key or f"{show_date}|{song}|{vibe}|{start_sec:.3f}").encode("utf-8")
    ).hexdigest()[:6]
    base = f"{date_part}_{song_part}_{vibe_part}_{_format_mmss(start_sec)}"
    # Keep prefix <= 47 chars so `roulette_<prefix>_<hash6>` fits strictly within 64 chars (B11)
    prefix = re.sub(r"[^a-zA-Z0-9_-]", "_", base)[:47].rstrip("_-")
    preset_id = f"roulette_{prefix}_{short_hash}"
    return validate_preset_id(preset_id)


def prune_roulette_presets(presets_dir: Path, *, keep_newest: int) -> list[str]:
    """Delete oldest `roulette_*.json` presets beyond `keep_newest` (keeps `roulette_live.json`)."""
    pdir = Path(presets_dir)
    if not pdir.is_dir() or keep_newest < 0:
        return []
    entries: list[tuple[float, Path]] = []
    for p in pdir.glob("roulette_*.json"):
        if p.stem == LIVE_AUDITION_PRESET_ID:
            continue
        created = p.stat().st_mtime
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("created") is not None:
                created = float(data["created"])
        except Exception:
            pass
        entries.append((created, p))
    entries.sort(key=lambda pair: pair[0], reverse=True)
    removed: list[str] = []
    for _, p in entries[keep_newest:]:
        p.unlink(missing_ok=True)
        removed.append(p.name)
    return removed


class PromptRouletteApp:
    """Transport-agnostic API logic for Prompt Roulette (also directly unit-testable)."""

    def __init__(
        self,
        store: PromptIndexStore,
        save_dir: Path,
        subtype: str = "PCM_16",
        *,
        presets_dir: Path = DEFAULT_A2A_PRESETS_DIR,
        bridge_url: str = DEFAULT_A2A_BRIDGE_URL,
        token_encoder: Callable[[np.ndarray], list[int]] | None = None,
        style_encoder: StyleEncoder | None = None,
        http_get: Callable[[str, float], tuple[int, str]] | None = None,
        verify_poll_delay_sec: float = 0.15,
        verify_max_polls: int = 8,
        default_smooth_morph: bool = True,
        default_morph_sec: float = DEFAULT_MORPH_SEC,
        default_morph_steps: int = DEFAULT_MORPH_STEPS,
        codebook: np.ndarray | None = None,
        codebook_path: Path | None = None,
    ) -> None:
        self.store = store
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.subtype = subtype
        self.presets_dir = Path(presets_dir)
        self.bridge_url = bridge_url.rstrip("/")
        self._style_encoder: StyleEncoder = style_encoder or LiveMusicCoCaEncoder(lazy=True)
        self._token_encoder = token_encoder
        self._send_lock = threading.Lock()
        self._default_smooth_morph = bool(default_smooth_morph)
        self._default_morph_sec = max(0.0, min(30.0, float(default_morph_sec)))
        self._default_morph_steps = max(2, min(12, int(default_morph_steps)))
        # Session-only target for future Roulette sends from Studio or the browser.
        self._prompt_span_sec: float | None = None
        self._bridge = BridgeClient(
            bridge_url=self.bridge_url,
            presets_dir=self.presets_dir,
            http_get=http_get,
            verify_poll_delay_sec=verify_poll_delay_sec,
            verify_max_polls=verify_max_polls,
        )
        self._morph = MorphController(
            bridge=self._bridge,
            presets_dir=self.presets_dir,
            codebook=codebook,
            codebook_path=codebook_path,
        )

    @property
    def _http_get(self) -> Callable[[str, float], tuple[int, str]]:
        return self._bridge.http_get

    @_http_get.setter
    def _http_get(self, fn: Callable[[str, float], tuple[int, str]]) -> None:
        self._bridge.http_get = fn

    def _encode_embedding_and_tokens(
        self, wav_48k: np.ndarray
    ) -> tuple[np.ndarray | None, list[int]]:
        # Always validate/frame input identically to Hello A2A (exact 10 s single clip, B1)
        if self._token_encoder is not None:
            prepare_musiccoca_10s_mono_16k(wav_48k)
            return None, validate_tokens(self._token_encoder(wav_48k))
        emb = l2_normalize(self._style_encoder.embed_audio(wav_48k))
        tokens = validate_tokens(self._style_encoder.tokenize(emb))
        return emb, tokens

    def _encode_tokens(self, wav_48k: np.ndarray) -> list[int]:
        _, tokens = self._encode_embedding_and_tokens(wav_48k)
        return tokens

    def morph_status(self) -> dict[str, Any]:
        """Return a snapshot of the current/last background SLERP morph state."""
        return self._morph.status()

    def cancel_active_morph(self) -> None:
        """Cancel any in-flight background SLERP prompt morph immediately."""
        self._morph.cancel(mode="stop")

    def cancel_morph(self, *, mode: str = "stop", reason: str = "") -> dict[str, Any]:
        """Cancel any active morph (`stop` or `finish`) and return the F3 JSON contract."""
        return self._morph.cancel(mode=mode, reason=reason)

    def wait_for_morph(self, timeout: float = 5.0) -> bool:
        """Wait for any active background SLERP morph thread to finish (for tests/shutdown)."""
        return self._morph.wait(timeout=timeout)

    def _resolve_morph_start(
        self, status: dict[str, Any], *, target_dim: int | None = None
    ) -> tuple[np.ndarray, list[int]] | None:
        return self._morph.resolve_start(status, target_dim=target_dim)

    def _build_slerp_morph_plan(
        self,
        emb_from: np.ndarray,
        tok_from: list[int],
        emb_to: np.ndarray,
        tok_to: list[int],
        *,
        max_steps: int,
        compare_k: int = 4,
    ) -> list[tuple[np.ndarray, list[int]]]:
        return build_slerp_morph_plan(
            self._style_encoder,
            emb_from,
            tok_from,
            emb_to,
            tok_to,
            max_steps=max_steps,
            compare_k=compare_k,
        )

    @staticmethod
    def _tokens_match_prefix(mtoks: Any, written_tokens: list[int]) -> bool | None:
        return tokens_match_prefix(mtoks, written_tokens)

    def resolve_saved_path(self, raw_name: str) -> Path | None:
        name = Path(unquote(raw_name)).name
        if not name or not name.endswith(".wav") or "/" in name or "\\" in name:
            return None
        candidate = (self.save_dir / name).resolve()
        if candidate.parent != self.save_dir.resolve():
            return None
        return candidate

    def get_meta(self) -> dict[str, Any]:
        resolved = self.save_dir.resolve()
        try:
            display_dir = str(resolved.relative_to(Path.cwd().resolve()))
        except ValueError:
            display_dir = str(resolved)
        return {
            "summary": self.store.get_summary(),
            "save_dir": display_dir,
            "saved": _list_saved_prompts(self.save_dir),
        }

    def roll(
        self,
        *,
        source: str = SOURCE_DEMIXED_ACCOMP,
        year: int | None = None,
        vibe: str = "all",
        keys_only: bool = False,
        query: str = "",
    ) -> dict[str, Any] | None:
        win = self.store.sample_window(
            source_mode=source,
            year=year,
            vibe=vibe,
            keys_only=keys_only,
            query=query,
        )
        if win is None:
            return None
        track_wins = self.store.get_track_windows(win.track_id)
        return {"window": win.to_dict(), "track_windows": track_wins}

    def render_wav_bytes(
        self,
        *,
        track_id: str,
        start_sec: float,
        duration_sec: float = DEFAULT_WINDOW_SEC,
        other_gain_db: float = 0.0,
    ) -> bytes:
        track = self.store.get_track(track_id)
        if track is None:
            raise KeyError(f"Unknown track_id: {track_id}")
        dur = min(30.0, max(2.0, float(duration_sec)))
        kdb = min(12.0, max(-12.0, float(other_gain_db)))
        audio = render_snippet_48k(
            Path(track.source_path),
            source_mode=track.source_mode,
            start_sec=float(start_sec),
            duration_sec=dur,
            other_gain_db=kdb,
        )
        return _encode_wav_bytes_48k(audio, subtype=self.subtype)

    def save_snippet(
        self,
        *,
        track_id: str,
        start_sec: float,
        duration_sec: float = DEFAULT_WINDOW_SEC,
        other_gain_db: float = 0.0,
        vibe: str = "groove",
        custom_label: str = "",
    ) -> dict[str, Any]:
        track = self.store.get_track(track_id)
        if track is None:
            raise KeyError(f"Unknown track_id: {track_id}")
        dur = min(30.0, max(2.0, float(duration_sec)))
        kdb = min(12.0, max(-12.0, float(other_gain_db)))
        audio = render_snippet_48k(
            Path(track.source_path),
            source_mode=track.source_mode,
            start_sec=float(start_sec),
            duration_sec=dur,
            other_gain_db=kdb,
        )
        filename = _build_safe_save_filename(
            show_date=track.show_date,
            song=track.song,
            vibe=vibe,
            start_sec=float(start_sec),
            source_mode=track.source_mode,
            custom_label=custom_label,
        )
        out_path = self.save_dir / filename
        # Always suffix on collision so custom labels never silently overwrite an earlier take (B10)
        if out_path.exists():
            stem = out_path.stem
            i = 2
            while (self.save_dir / f"{stem}_{i}.wav").exists():
                i += 1
            filename = f"{stem}_{i}.wav"
            out_path = self.save_dir / filename

        write_pcm_48k(out_path, audio, sample_rate=TARGET_SAMPLE_RATE, subtype=self.subtype)
        return {
            "ok": True,
            "filename": filename,
            "path": str(out_path.resolve()),
            "sample_rate": TARGET_SAMPLE_RATE,
            "duration_sec": round(audio.shape[0] / float(TARGET_SAMPLE_RATE), 3),
        }

    def bridge_status(self) -> dict[str, Any]:
        """Probe the local Hello A2A bridge (`127.0.0.1:62422/api/status`)."""
        return self._bridge.status().to_dict()

    def set_prompt_span(self, seconds: object) -> None:
        """None restores the original timing. Never retime an in-flight prompt."""
        if seconds is None:
            self._prompt_span_sec = None
        elif type(seconds) in (int, float) and 1 <= seconds <= 30:
            self._prompt_span_sec = float(seconds)
        else:
            raise ValueError("Expected span_sec from 1 to 30 seconds or null to reset")

    def prompt_span(self) -> dict[str, Any]:
        return {"ok": True, "span_sec": self._prompt_span_sec}

    def send_to_a2a(
        self,
        *,
        track_id: str = "",
        start_sec: float = 0.0,
        duration_sec: float = MUSICCOCA_CLIP_SEC,
        other_gain_db: float = 0.0,
        vibe: str = "groove",
        custom_label: str = "",
        saved_filename: str = "",
        keep_preset: bool = False,
        pin_roles: bool = True,
        smooth_morph: bool | None = None,
        morph_sec: float | None = None,
        morph_steps: int | None = None,
    ) -> dict[str, Any]:
        """Encode exact 10 s float mix -> write `a2a_presets/<id>.json` -> push & verify live."""
        span_sec = self._prompt_span_sec if morph_sec is None else None
        self.cancel_active_morph()
        with self._send_lock:
            # Cancel again after acquiring _send_lock to defeat R7 overlapping sends
            self.cancel_active_morph()
            provenance: dict[str, Any]
            if saved_filename.strip():
                wav_path = self.resolve_saved_path(saved_filename)
                if wav_path is None or not wav_path.is_file():
                    raise KeyError(f"Saved WAV not found: {saved_filename}")
                audio, sr = read_audio_stereo_48k(wav_path)
                assert sr == TARGET_SAMPLE_RATE, f"Expected {TARGET_SAMPLE_RATE} Hz, got {sr}"
                stem = wav_path.stem
                preset_id = _build_safe_preset_id(
                    show_date="",
                    song=stem,
                    vibe="",
                    start_sec=0.0,
                    custom_label=custom_label,
                    unique_key=f"saved|{wav_path.name}",
                )
                title = custom_label.strip() or f"Roulette: {stem}"
                provenance = {
                    "source": "prompt_roulette_saved",
                    "saved_filename": wav_path.name,
                    "resampler": "soxr_vhq_16k",
                }
            else:
                track = self.store.get_track(track_id)
                if track is None:
                    raise KeyError(f"Unknown track_id: {track_id}")
                kdb = min(12.0, max(-12.0, float(other_gain_db)))
                audio = render_snippet_raw_48k(
                    Path(track.source_path),
                    source_mode=track.source_mode,
                    start_sec=float(start_sec),
                    duration_sec=MUSICCOCA_CLIP_SEC,
                    other_gain_db=kdb,
                )
                use_named = bool(keep_preset or custom_label.strip())
                if use_named:
                    preset_id = _build_safe_preset_id(
                        show_date=track.show_date,
                        song=track.song,
                        vibe=vibe,
                        start_sec=float(start_sec),
                        custom_label=custom_label,
                        unique_key=f"{track.track_id}|{start_sec:.3f}|{kdb:.2f}",
                    )
                else:
                    preset_id = LIVE_AUDITION_PRESET_ID
                title = (
                    custom_label.strip()
                    if custom_label.strip()
                    else f"Roulette: {track.song} ({vibe} @ {_format_mmss(start_sec)})"
                )
                provenance = {
                    "source": "prompt_roulette",
                    "track_id": track.track_id,
                    "source_mode": track.source_mode,
                    "source_path": track.source_path,
                    "show_date": track.show_date,
                    "venue": track.venue,
                    "song": track.song,
                    "start_sec": round(float(start_sec), 3),
                    "window_sec": MUSICCOCA_CLIP_SEC,
                    "other_gain_db": round(kdb, 2),
                    "resampler": "soxr_vhq_16k",
                }

            target_emb, tokens = self._encode_embedding_and_tokens(audio)

            self.presets_dir.mkdir(parents=True, exist_ok=True)
            preset_path = self.presets_dir / f"{preset_id}.json"
            payload = build_preset_payload(
                title=title,
                tokens=tokens,
                roles=VALID_ROLES,
                created=time.time(),
                provenance=provenance,
            )
            atomic_write_json(preset_path, payload)

            status = self.bridge_status()
            delivered = False
            verified_applied = False
            applied_prompt_id = ""
            tokens_matched: bool | None = None
            bridge_error = ""
            morphing = False
            morph_step_count = 1

            use_morph = self._default_smooth_morph if smooth_morph is None else bool(smooth_morph)
            use_morph_sec = (
                self._default_morph_sec
                if morph_sec is None
                else max(0.0, min(30.0, float(morph_sec)))
            )
            use_morph_steps = (
                self._default_morph_steps
                if morph_steps is None
                else max(2, min(12, int(morph_steps)))
            )
            if span_sec is not None:
                use_morph_sec = span_sec

            if status["reachable"] and status["connected"]:
                roles_param: str | None = None
                if pin_roles:
                    if status.get("prompt_epoch") is not None:
                        roles_param = "keep"
                    else:
                        active_roles = status["roles"]
                        roles_param = ",".join(active_roles) if active_roles else "auto"

                plan: list[tuple[np.ndarray, list[int]]] = []
                if use_morph and use_morph_sec > 0.0 and target_emb is not None:
                    start = self._morph.resolve_start(
                        status, target_dim=int(target_emb.shape[-1])
                    )
                    if start is not None:
                        prev_emb, prev_toks = start
                        plan = build_slerp_morph_plan(
                            self._style_encoder,
                            prev_emb,
                            prev_toks,
                            target_emb,
                            tokens,
                            max_steps=use_morph_steps,
                        )

                if len(plan) >= 2:
                    push_res, morphing, morph_step_count = self._morph.start_morph(
                        plan=plan,
                        preset_id=preset_id,
                        title=title,
                        target_emb=target_emb,
                        tokens=tokens,
                        provenance=provenance,
                        roles_param=roles_param,
                        morph_sec=use_morph_sec,
                        span_sec=span_sec,
                    )
                else:
                    push_res = self._morph.push_direct(
                        preset_id=preset_id,
                        title=title,
                        target_emb=target_emb,
                        tokens=tokens,
                        provenance=provenance,
                        roles_param=roles_param,
                    )
                delivered = push_res.delivered
                verified_applied = push_res.verified
                applied_prompt_id = push_res.applied_id
                tokens_matched = push_res.tokens_matched
                bridge_error = push_res.error

            sent_live = bool(delivered and verified_applied and tokens_matched is not False)
            if sent_live and morphing:
                msg = (
                    f"⚡ Gliding in Hello A2A ({morph_step_count} SLERP stones / "
                    f"{use_morph_sec:.0f}s) — {title}"
                )
            elif sent_live:
                slot_note = "live slot" if preset_id == LIVE_AUDITION_PRESET_ID else preset_id
                msg = f"⚡ Live in Hello A2A (verified: {slot_note}) — {title}"
            elif delivered and not verified_applied:
                msg = (
                    f"Delivered {preset_id}.json to bridge, but Hello A2A stayed on "
                    f"promptId={applied_prompt_id or '<empty>'} (check --presets-dir matches Hello A2A)"
                )
            elif status["reachable"]:
                detail = f" ({bridge_error})" if bridge_error else " — open Hello A2A to connect"
                msg = f"Saved preset {preset_id}.json{detail}"
            else:
                msg = (
                    f"Saved preset {preset_id}.json to a2a_presets/ "
                    "(start ./clients/java/run-console.sh before Hello A2A for 1-click live switching)"
                )

            return {
                "ok": True,
                "preset_id": preset_id,
                "title": title,
                "preset_path": str(preset_path.resolve()),
                "tokens": tokens,
                "delivered": delivered,
                "verified_applied": verified_applied,
                "applied_prompt_id": applied_prompt_id,
                "tokens_matched": tokens_matched,
                "sent_live": sent_live,
                "morphing": morphing,
                "morph_steps": morph_step_count,
                "span_sec": span_sec if morphing else None,
                "bridge_connected": bool(status["connected"]),
                "message": msg,
            }

    def build_gain_ladder(
        self,
        *,
        track_id: str,
        start_sec: float,
        custom_label: str = "",
        glide_steps: int = 15,
    ) -> dict[str, Any]:
        """Export a calibrated 3-rung (`-12 / -6 / 0 dB`) gain ladder from a demixed pocket."""
        track = self.store.get_track(track_id)
        if track is None:
            raise KeyError(f"Unknown track_id: {track_id}")
        if track.source_mode != SOURCE_DEMIXED_ACCOMP:
            raise ValueError(
                "Gain ladders require an Accomp Only (guitar-free) demixed pocket, not raw full-mix audio."
            )
        title = custom_label.strip() or f"Goose: {track.song} ({track.show_date} @ {_format_mmss(start_sec)})"
        slug = custom_label.strip() or f"{track.song}_{_format_mmss(start_sec)}"
        with self._send_lock:
            res = export_gain_ladder_from_slice(
                Path(track.source_path),
                start_sec=float(start_sec),
                title=title,
                out_dir=self.presets_dir,
                encoder=self._style_encoder,
                label_slug=slug,
                glide_steps=max(2, min(25, int(glide_steps))),
            )
        n_stones = res["ladders"].get(res["ladder_id"], 0)
        return {
            "ok": True,
            **res,
            "message": (
                f"🪜 Built Gain Ladder '{res['ladder_title']}' (3 rungs + {n_stones} glide stones) "
                "-> click Reload in MRT3 Live Console!"
            ),
        }

    def dismiss(self, window_id: int) -> dict[str, Any]:
        ok = self.store.dismiss_window(int(window_id))
        return {"ok": ok, "window_id": int(window_id)}

    def undo_dismiss(self, window_id: int) -> dict[str, Any]:
        ok = self.store.undo_dismiss_window(int(window_id))
        return {"ok": ok, "window_id": int(window_id)}

    def delete_saved(self, raw_name: str) -> str | None:
        target = self.resolve_saved_path(raw_name)
        if target is None or not target.is_file():
            return None
        target.unlink()
        return target.name


class PromptRouletteServer(ThreadingHTTPServer):
    """Threading HTTP server holding store and save-dir state cleanly."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        store: PromptIndexStore,
        save_dir: Path,
        subtype: str = "PCM_16",
        *,
        presets_dir: Path = DEFAULT_A2A_PRESETS_DIR,
        bridge_url: str = DEFAULT_A2A_BRIDGE_URL,
        allow_non_loopback: bool = False,
        style_encoder: StyleEncoder | None = None,
        token_encoder: Callable[[np.ndarray], list[int]] | None = None,
        http_get: Callable[[str, float], tuple[int, str]] | None = None,
        codebook: np.ndarray | None = None,
        codebook_path: Path | None = None,
    ) -> None:
        self.app = PromptRouletteApp(
            store=store,
            save_dir=save_dir,
            subtype=subtype,
            presets_dir=presets_dir,
            bridge_url=bridge_url,
            style_encoder=style_encoder,
            token_encoder=token_encoder,
            http_get=http_get,
            codebook=codebook,
            codebook_path=codebook_path,
        )
        self.store = store
        self.save_dir = self.app.save_dir
        self.subtype = subtype
        self.allow_non_loopback = allow_non_loopback
        super().__init__(server_address, _PromptRouletteHandler)


class _PromptRouletteHandler(BaseHTTPRequestHandler):
    server: PromptRouletteServer

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("HTTP %s - " + format, self.address_string(), *args)

    def _check_loopback_request(self, *, require_json: bool = False) -> bool:
        if not self.server.allow_non_loopback:
            host = self.headers.get("Host", "")
            if not _is_loopback_host(host):
                self._send_json({"error": f"Forbidden Host header: {host}"}, HTTPStatus.FORBIDDEN)
                return False
            origin = self.headers.get("Origin", "")
            if origin and not _is_allowed_origin(origin):
                self._send_json(
                    {"error": f"Forbidden cross-origin request: {origin}"}, HTTPStatus.FORBIDDEN
                )
                return False
        if require_json:
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                self._send_json(
                    {"error": "POST requests require Content-Type: application/json"},
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                )
                return False
        return True

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(
        self,
        raw: bytes,
        content_type: str,
        status: int = HTTPStatus.OK,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        if not self._check_loopback_request(require_json=False):
            return
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._send_bytes(_INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return

        if path == "/api/meta":
            try:
                self._send_json(self.server.app.get_meta())
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if path == "/api/a2a/status":
            st_payload = self.server.app.bridge_status()
            st_payload["morph"] = self.server.app.morph_status()
            self._send_json(st_payload)
            return

        if path == "/api/prompt_glide":
            self._send_json(self.server.app.prompt_span())
            return

        if path == "/api/roll":
            try:
                source = qs.get("source", [SOURCE_DEMIXED_ACCOMP])[0]
                year_raw = qs.get("year", [""])[0].strip()
                year = int(year_raw) if year_raw.isdigit() else None
                vibe = qs.get("vibe", ["all"])[0]
                keys_only = qs.get("keys_only", ["0"])[0] in ("1", "true", "yes")
                q = qs.get("q", [""])[0]
                rolled = self.server.app.roll(
                    source=source, year=year, vibe=vibe, keys_only=keys_only, query=q
                )
            except Exception as exc:
                logger.exception("Failed rolling prompt window")
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            if rolled is None:
                self._send_json(
                    {"error": "No matching windows found for active filters.", "window": None},
                    status=HTTPStatus.NOT_FOUND,
                )
                return
            self._send_json(rolled)
            return

        if path == "/api/snippet":
            try:
                track_id = qs.get("track_id", [""])[0]
                start_sec = float(qs.get("start", ["0.0"])[0])
                duration_sec = float(qs.get("duration", [str(DEFAULT_WINDOW_SEC)])[0])
                other_gain_db = float(qs.get("other_gain_db", ["0.0"])[0])
            except (TypeError, ValueError) as exc:
                self._send_json({"error": f"Invalid query parameters: {exc}"}, HTTPStatus.BAD_REQUEST)
                return
            try:
                wav_bytes = self.server.app.render_wav_bytes(
                    track_id=track_id,
                    start_sec=start_sec,
                    duration_sec=duration_sec,
                    other_gain_db=other_gain_db,
                )
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
                return
            except Exception as exc:
                logger.exception("Failed rendering snippet for %s", track_id)
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_bytes(wav_bytes, "audio/wav")
            return

        if path.startswith("/api/saved/"):
            fname = path[len("/api/saved/") :]
            target = self.server.app.resolve_saved_path(fname)
            if target is None or not target.is_file():
                self._send_json({"error": "Saved WAV not found."}, HTTPStatus.NOT_FOUND)
                return
            ascii_fallback = re.sub(r"[^A-Za-z0-9._-]", "_", target.name)
            rfc5987 = quote(target.name, safe="")
            self._send_bytes(
                target.read_bytes(),
                "audio/wav",
                extra_headers={
                    "Content-Disposition": (
                        f'inline; filename="{ascii_fallback}"; filename*=UTF-8\'\'{rfc5987}'
                    )
                },
            )
            return

        self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if not self._check_loopback_request(require_json=True):
            return
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": f"Invalid JSON body: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/save":
            try:
                res = self.server.app.save_snippet(
                    track_id=str(body.get("track_id", "")),
                    start_sec=float(body.get("start_sec", 0.0)),
                    duration_sec=float(body.get("duration_sec", DEFAULT_WINDOW_SEC)),
                    other_gain_db=float(body.get("other_gain_db", 0.0)),
                    vibe=str(body.get("vibe", "groove")),
                    custom_label=str(body.get("custom_label", "")),
                )
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
                return
            except (TypeError, ValueError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            except Exception as exc:
                logger.exception("Failed saving prompt WAV")
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_json(res)
            return

        if path == "/api/prompt_glide":
            try:
                self.server.app.set_prompt_span(body["span_sec"])
            except (KeyError, ValueError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json(self.server.app.prompt_span())
            return

        if path == "/api/send_a2a":
            try:
                res = self.server.app.send_to_a2a(
                    track_id=str(body.get("track_id", "")),
                    start_sec=float(body.get("start_sec", 0.0)),
                    duration_sec=float(body.get("duration_sec", MUSICCOCA_CLIP_SEC)),
                    other_gain_db=float(body.get("other_gain_db", 0.0)),
                    vibe=str(body.get("vibe", "groove")),
                    custom_label=str(body.get("custom_label", "")),
                    saved_filename=str(body.get("saved_filename", "")),
                    keep_preset=bool(body.get("keep_preset", False)),
                    pin_roles=bool(body.get("pin_roles", True)),
                    smooth_morph=(
                        None if "smooth_morph" not in body else bool(body.get("smooth_morph"))
                    ),
                    morph_sec=(
                        None if "morph_sec" not in body else float(body["morph_sec"])
                    ),
                    morph_steps=(
                        None if "morph_steps" not in body else int(body["morph_steps"])
                    ),
                )
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
                return
            except (TypeError, ValueError, AssertionError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            except Exception as exc:
                logger.exception("Failed sending prompt to Hello A2A")
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_json(res)
            return

        if path == "/api/build_ladder":
            try:
                res = self.server.app.build_gain_ladder(
                    track_id=str(body.get("track_id", "")),
                    start_sec=float(body.get("start_sec", 0.0)),
                    custom_label=str(body.get("custom_label", "")),
                    glide_steps=int(body.get("glide_steps", 15)),
                )
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
                return
            except (TypeError, ValueError, AssertionError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            except Exception as exc:
                logger.exception("Failed building gain ladder")
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_json(res)
            return

        if path == "/api/cancel_morph":
            try:
                mode = str(body.get("mode", "stop"))
                reason = str(body.get("reason", ""))
                res = self.server.app.cancel_morph(mode=mode, reason=reason)
            except (TypeError, ValueError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            except Exception as exc:
                logger.exception("Failed cancelling morph")
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_json(res)
            return

        if path == "/api/dismiss":
            try:
                self._send_json(self.server.app.dismiss(int(body.get("window_id", 0))))
            except (TypeError, ValueError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/undo_dismiss":
            try:
                self._send_json(self.server.app.undo_dismiss(int(body.get("window_id", 0))))
            except (TypeError, ValueError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)

    def do_DELETE(self) -> None:
        if not self._check_loopback_request(require_json=False):
            return
        parsed = urlparse(self.path)
        path = parsed.path
        if path.startswith("/api/saved/"):
            fname = path[len("/api/saved/") :]
            deleted = self.server.app.delete_saved(fname)
            if deleted is None:
                self._send_json({"error": "Saved WAV not found."}, HTTPStatus.NOT_FOUND)
                return
            self._send_json({"ok": True, "deleted": deleted})
            return
        self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)


def create_server(
    store: PromptIndexStore,
    save_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    subtype: str = "PCM_16",
    presets_dir: Path = DEFAULT_A2A_PRESETS_DIR,
    bridge_url: str = DEFAULT_A2A_BRIDGE_URL,
    allow_non_loopback: bool = False,
    style_encoder: StyleEncoder | None = None,
    token_encoder: Callable[[np.ndarray], list[int]] | None = None,
    http_get: Callable[[str, float], tuple[int, str]] | None = None,
    codebook: np.ndarray | None = None,
    codebook_path: Path | None = None,
) -> PromptRouletteServer:
    """Create a configured PromptRouletteServer bound to host:port."""
    return PromptRouletteServer(
        (host, port),
        store=store,
        save_dir=save_dir,
        subtype=subtype,
        presets_dir=presets_dir,
        bridge_url=bridge_url,
        allow_non_loopback=allow_non_loopback,
        style_encoder=style_encoder,
        token_encoder=token_encoder,
        http_get=http_get,
        codebook=codebook,
        codebook_path=codebook_path,
    )
