"""SLERP prompt morph planning, start-point resolution, and background worker controller."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mrt3_goose.export.a2a_presets import (
    StyleEncoder,
    slerp_unit,
    validate_tokens,
)
from mrt3_goose.prompts.bridge_client import BridgeClient, PushResult, tokens_match_prefix
from mrt3_goose.prompts.codebook import decode_tokens_to_embedding, load_codebook

logger = logging.getLogger(__name__)

MORPH_SLOT_A_ID = "glide_roulette_morph_a"
MORPH_SLOT_B_ID = "glide_roulette_morph_b"
DEFAULT_MORPH_SEC = 6.0
DEFAULT_MORPH_STEPS = 6
ROULETTE_OWNER = "roulette"


@dataclass(frozen=True)
class _ActiveMorphTarget:
    preset_id: str
    title: str
    target_emb: np.ndarray | None
    tokens: list[int]
    provenance: dict[str, Any]
    roles_param: str | None


def build_slerp_morph_plan(
    style_encoder: StyleEncoder,
    emb_from: np.ndarray,
    tok_from: list[int],
    emb_to: np.ndarray,
    tok_to: list[int],
    *,
    max_steps: int,
    compare_k: int = 4,
) -> list[tuple[np.ndarray, list[int]]]:
    """Compute intermediate SLERP stepping stones in MusicCoCa space ending at `emb_to`."""
    start_k = min(compare_k, len(tok_from), len(tok_to))
    if start_k > 0 and tok_from[:start_k] == tok_to[:start_k]:
        return [(emb_to, tok_to)]
    intermediates: list[tuple[np.ndarray, list[int]]] = []
    last_prefix = tok_from[:compare_k]
    start_prefix = tok_from[:start_k]
    probe_count = max(21, max_steps * 5)
    for i in range(1, probe_count - 1):
        alpha = i / float(probe_count - 1)
        emb = slerp_unit(emb_from, emb_to, alpha)
        toks = validate_tokens(style_encoder.tokenize(emb))
        prefix = toks[:compare_k]
        if (
            prefix != last_prefix
            and (start_k == 0 or toks[:start_k] != start_prefix)
            and prefix != tok_to[:compare_k]
        ):
            intermediates.append((emb, toks))
            last_prefix = prefix
    max_inter = max(0, max_steps - 1)
    if len(intermediates) > max_inter and max_inter > 0:
        idxs = np.round(np.linspace(0, len(intermediates) - 1, max_inter)).astype(int)
        picked: list[tuple[np.ndarray, list[int]]] = []
        seen: set[int] = set()
        for idx in idxs.tolist():
            if idx not in seen:
                picked.append(intermediates[idx])
                seen.add(idx)
        intermediates = picked
    elif max_inter == 0:
        intermediates = []
    return [*intermediates, (emb_to, tok_to)]


def read_preset_tokens(presets_dir: Path, preset_id: str) -> list[int] | None:
    """Read 12 MusicCoCa tokens from `<presets_dir>/<preset_id>.json` if present."""
    pid = (preset_id or "").strip()
    if not pid or "/" in pid or "\\" in pid or pid.startswith("."):
        return None
    try:
        candidate = (presets_dir / f"{pid}.json").resolve()
        if candidate.parent != presets_dir.resolve() or not candidate.is_file():
            return None
        data = json.loads(candidate.read_text(encoding="utf-8"))
        raw_tokens = data.get("tokens") if isinstance(data, dict) else None
        if isinstance(raw_tokens, list):
            return validate_tokens(raw_tokens)
    except Exception:
        return None
    return None


class MorphController:
    """Owns morph generation, cancel event, worker thread, last-live cache, and state."""

    def __init__(
        self,
        *,
        bridge: BridgeClient,
        presets_dir: Path,
        codebook: np.ndarray | None = None,
        codebook_path: Path | None = None,
    ) -> None:
        self._bridge = bridge
        self._presets_dir = Path(presets_dir)
        if codebook is not None:
            self._codebook: np.ndarray | None = np.ascontiguousarray(codebook, dtype=np.float32)
        elif codebook_path is not None and Path(codebook_path).is_file():
            self._codebook = load_codebook(Path(codebook_path))
        else:
            self._codebook = None
        self._morph_lock = threading.Lock()
        self._last_live_embedding: np.ndarray | None = None
        self._last_live_tokens: list[int] | None = None
        self._last_live_preset_id: str = ""
        self._active_target: _ActiveMorphTarget | None = None
        self._morph_gen: int = 0
        self._morph_cancel: threading.Event | None = None
        self._morph_thread: threading.Thread | None = None
        self._morph_state: dict[str, Any] = {
            "state": "idle",
            "step": 0,
            "total": 0,
            "target_preset_id": "",
            "error": "",
        }

    def status(self) -> dict[str, Any]:
        """Return a snapshot of the current/last background SLERP morph state."""
        with self._morph_lock:
            return dict(self._morph_state)

    def cancel(self, *, mode: str = "stop", reason: str = "") -> dict[str, Any]:
        """Cancel any in-flight SLERP morph (F3 contract: `stop` or `finish`, idempotent)."""
        clean_mode = (mode or "stop").strip().lower()
        if clean_mode not in ("stop", "finish"):
            raise ValueError(f"Unsupported cancel_morph mode: {mode!r} (expected 'stop' or 'finish')")
        with self._morph_lock:
            was_active = self._morph_state.get("state") == "running"
            stopped_at_step = int(self._morph_state.get("step", 0))
            total_steps = int(self._morph_state.get("total", 0))
            target_preset_id = str(self._morph_state.get("target_preset_id", ""))
            active_target = self._active_target if was_active else None
            self._morph_gen += 1
            if self._morph_cancel is not None:
                self._morph_cancel.set()
            if was_active:
                self._morph_state = {
                    **self._morph_state,
                    "state": "cancelled",
                    "error": reason or "",
                }
                self._active_target = None

        # Wait out any push already past its generation check before returning
        with self._bridge.push_lock:
            if clean_mode == "finish" and was_active and active_target is not None:
                fin_res = self._bridge.push_preset_locked(
                    preset_id=active_target.preset_id,
                    title=active_target.title,
                    tokens=active_target.tokens,
                    provenance=active_target.provenance,
                    roles_param=active_target.roles_param,
                    owner=ROULETTE_OWNER,
                    if_epoch=None,
                    verify=True,
                )
                if fin_res.delivered and fin_res.verified and fin_res.tokens_matched is not False:
                    with self._morph_lock:
                        if active_target.target_emb is not None:
                            self._last_live_embedding = active_target.target_emb
                            self._last_live_tokens = active_target.tokens
                        self._last_live_preset_id = active_target.preset_id
                        self._morph_state = {
                            "state": "done",
                            "step": total_steps,
                            "total": total_steps,
                            "target_preset_id": active_target.preset_id,
                            "error": "",
                        }
                else:
                    with self._morph_lock:
                        self._morph_state = {
                            "state": "failed",
                            "step": stopped_at_step,
                            "total": total_steps,
                            "target_preset_id": active_target.preset_id,
                            "error": fin_res.error or "finish push unverified",
                        }

        with self._morph_lock:
            live_preset_id = self._last_live_preset_id

        return {
            "ok": True,
            "was_active": was_active,
            "mode": clean_mode,
            "stopped_at_step": stopped_at_step,
            "total_steps": total_steps,
            "live_preset_id": live_preset_id,
            "target_preset_id": target_preset_id,
        }

    def wait(self, timeout: float = 5.0) -> bool:
        """Wait for any active background SLERP morph thread to finish (for tests/shutdown)."""
        with self._morph_lock:
            t = self._morph_thread
        if t is None:
            return True
        t.join(timeout=timeout)
        return not t.is_alive()

    def resolve_start(
        self, status: dict[str, Any], *, target_dim: int | None = None
    ) -> tuple[np.ndarray, list[int]] | None:
        """Determine the true SLERP start `(embedding, tokens)` from live bridge status (Q2.2)."""
        live = status.get("mulan_tokens")
        if not isinstance(live, list):
            return None
        live_ints: list[int] = []
        for tok in live:
            try:
                val = int(tok)
            except (TypeError, ValueError):
                break
            if val < 0:
                break
            live_ints.append(val)
        k_live = len(live_ints)
        if k_live == 0:
            return None
        n = min(3, k_live)
        with self._morph_lock:
            emb = self._last_live_embedding
            toks = self._last_live_tokens
            pid = self._last_live_preset_id
        if (
            emb is not None
            and toks is not None
            and pid
            and pid == status.get("prompt_id")
            and len(toks) >= n
            and toks[:n] == live_ints[:n]
        ):
            if target_dim is None or int(emb.shape[-1]) == target_dim:
                return emb, list(toks)
        if self._codebook is not None and (
            target_dim is None or int(self._codebook.shape[-1]) == target_dim
        ):
            disk = read_preset_tokens(self._presets_dir, str(status.get("prompt_id") or ""))
            use = (
                disk
                if (disk is not None and len(disk) >= n and disk[:n] == live_ints[:n])
                else live_ints[:k_live]
            )
            try:
                decoded = decode_tokens_to_embedding(self._codebook, use)
            except Exception:
                return None
            return decoded, list(use)
        return None

    def start_morph(
        self,
        *,
        plan: list[tuple[np.ndarray, list[int]]],
        preset_id: str,
        title: str,
        target_emb: np.ndarray | None,
        tokens: list[int],
        provenance: dict[str, Any],
        roles_param: str | None,
        morph_sec: float,
        span_sec: float | None = None,
    ) -> tuple[PushResult, bool, int]:
        """Push stone 1 as a takeover (`owner=roulette`) and run stones 2..N with `if_epoch`."""
        first_emb, first_toks = plan[0]
        total_steps = len(plan)
        first_title = f"Gliding -> {title} (1/{total_steps})"
        with self._bridge.push_lock:
            first_dispatch = time.monotonic()
            res1 = self._bridge.push_preset_locked(
                preset_id=MORPH_SLOT_A_ID,
                title=first_title,
                tokens=first_toks,
                provenance={**provenance, "morph_step": 1, "morph_total": total_steps},
                roles_param=roles_param,
                owner=ROULETTE_OWNER,
                if_epoch=None,
                verify=True,
            )
        if res1.superseded:
            with self._morph_lock:
                self._active_target = None
                self._morph_state = {
                    "state": "superseded",
                    "step": 0,
                    "total": total_steps,
                    "target_preset_id": preset_id,
                    "error": "",
                }
            return res1, False, 1

        if res1.delivered and res1.verified and res1.tokens_matched is not False:
            morph_epoch = res1.prompt_epoch
            cancel_ev = threading.Event()
            target_info = _ActiveMorphTarget(
                preset_id=preset_id,
                title=title,
                target_emb=target_emb,
                tokens=list(tokens),
                provenance=dict(provenance),
                roles_param=roles_param,
            )
            with self._morph_lock:
                self._last_live_embedding = first_emb
                self._last_live_tokens = first_toks
                self._last_live_preset_id = MORPH_SLOT_A_ID
                self._active_target = target_info
                self._morph_gen += 1
                my_gen = self._morph_gen
                self._morph_cancel = cancel_ev
                self._morph_state = {
                    "state": "running",
                    "step": 1,
                    "span_sec": span_sec,
                    "dispatch_sec": [0.0],
                    "total": total_steps,
                    "target_preset_id": preset_id,
                    "error": "",
                }

            remaining = plan[1:]
            step_delay = morph_sec / float(total_steps)

            def _run_morph() -> None:
                last_pushed_slot = MORPH_SLOT_A_ID
                last_pushed_tokens = first_toks
                dispatches = [0.0]
                for idx_off, (s_emb, s_toks) in enumerate(remaining, start=2):
                    # Keep the original per-step wait unless the player chose a first-to-last
                    # span. Anchor that schedule to the first dispatch, including verification.
                    delay = step_delay
                    if span_sec is not None:
                        interval = span_sec / len(remaining)
                        deadline = first_dispatch + (idx_off - 1) * interval
                        # Avoid firing multiple changes back-to-back after a bridge stall.
                        delay = max(deadline - time.monotonic(), min(0.1, interval / 2))
                    if cancel_ev.wait(delay):
                        return
                    with self._morph_lock:
                        if self._morph_gen != my_gen:
                            return
                    # F5 stopgap guard (kept as second check alongside bridge if_epoch)
                    st_guard = self._bridge.status()
                    if (
                        not st_guard.reachable
                        or not st_guard.connected
                        or st_guard.prompt_id != last_pushed_slot
                        or tokens_match_prefix(st_guard.mulan_tokens, last_pushed_tokens)
                        is not True
                    ):
                        with self._morph_lock:
                            if self._morph_gen == my_gen:
                                self._active_target = None
                                self._morph_state = {
                                    "state": "superseded",
                                    "step": idx_off - 1,
                                    "total": total_steps,
                                    "target_preset_id": preset_id,
                                    "error": "",
                                }
                        return
                    is_final = idx_off == total_steps
                    if is_final:
                        slot_id = preset_id
                        step_title = title
                        step_prov = provenance
                    else:
                        slot_id = MORPH_SLOT_B_ID if (idx_off % 2 == 0) else MORPH_SLOT_A_ID
                        step_title = f"Gliding -> {title} ({idx_off}/{total_steps})"
                        step_prov = {
                            **provenance,
                            "morph_step": idx_off,
                            "morph_total": total_steps,
                        }
                    with self._bridge.push_lock:
                        with self._morph_lock:
                            if self._morph_gen != my_gen:
                                return
                        dispatches.append(round(time.monotonic() - first_dispatch, 4))
                        step_res = self._bridge.push_preset_locked(
                            preset_id=slot_id,
                            title=step_title,
                            tokens=s_toks,
                            provenance=step_prov,
                            roles_param=roles_param,
                            owner=ROULETTE_OWNER,
                            if_epoch=morph_epoch,
                            verify=False,
                        )
                    if step_res.superseded:
                        logger.info(
                            "SLERP prompt morph step %d/%d superseded by %s; stopping cleanly",
                            idx_off,
                            total_steps,
                            step_res.prompt_owner or "external",
                        )
                        with self._morph_lock:
                            if self._morph_gen == my_gen:
                                self._active_target = None
                                self._morph_state = {
                                    "state": "superseded",
                                    "step": idx_off - 1,
                                    "total": total_steps,
                                    "target_preset_id": preset_id,
                                    "error": "",
                                }
                        return
                    if not step_res.delivered:
                        logger.warning(
                            "SLERP prompt morph step %d/%d failed: %s; falling back to final target",
                            idx_off,
                            total_steps,
                            step_res.error,
                        )
                        with self._bridge.push_lock:
                            with self._morph_lock:
                                if self._morph_gen != my_gen:
                                    return
                                self._active_target = None
                                self._morph_state = {
                                    "state": "failed",
                                    "step": idx_off,
                                    "total": total_steps,
                                    "target_preset_id": preset_id,
                                    "error": step_res.error or f"step {idx_off} failed",
                                }
                            fb_res = self._bridge.push_preset_locked(
                                preset_id=preset_id,
                                title=title,
                                tokens=tokens,
                                provenance=provenance,
                                roles_param=roles_param,
                                owner=ROULETTE_OWNER,
                                if_epoch=morph_epoch,
                                verify=False,
                            )
                            if fb_res.delivered and target_emb is not None:
                                with self._morph_lock:
                                    if self._morph_gen == my_gen:
                                        self._last_live_embedding = target_emb
                                        self._last_live_tokens = tokens
                                        self._last_live_preset_id = preset_id
                        return
                    last_pushed_slot = slot_id
                    last_pushed_tokens = s_toks
                    with self._morph_lock:
                        if self._morph_gen != my_gen:
                            return
                        self._last_live_embedding = s_emb
                        self._last_live_tokens = s_toks
                        self._last_live_preset_id = slot_id
                        if is_final:
                            self._active_target = None
                        self._morph_state = {
                            "state": "done" if is_final else "running",
                            "step": idx_off,
                            "span_sec": span_sec,
                            "dispatch_sec": list(dispatches),
                            "total": total_steps,
                            "target_preset_id": preset_id,
                            "error": "",
                        }

            worker = threading.Thread(
                target=_run_morph,
                name="mrt-prompt-slerp-morph",
                daemon=True,
            )
            with self._morph_lock:
                self._morph_thread = worker
            worker.start()
            return res1, True, total_steps

        first_err = res1.error or "stone 1 unverified"
        with self._morph_lock:
            self._active_target = None
            self._morph_state = {
                "state": "failed",
                "step": 1,
                "total": total_steps,
                "target_preset_id": preset_id,
                "error": first_err,
            }
        with self._bridge.push_lock:
            fb_res = self._bridge.push_preset_locked(
                preset_id=preset_id,
                title=title,
                tokens=tokens,
                provenance=provenance,
                roles_param=roles_param,
                owner=ROULETTE_OWNER,
                if_epoch=None,
                verify=True,
            )
        if fb_res.delivered and fb_res.verified and fb_res.tokens_matched is not False and target_emb is not None:
            with self._morph_lock:
                self._last_live_embedding = target_emb
                self._last_live_tokens = tokens
                self._last_live_preset_id = preset_id
        return fb_res, False, 1

    def push_direct(
        self,
        *,
        preset_id: str,
        title: str,
        target_emb: np.ndarray | None,
        tokens: list[int],
        provenance: dict[str, Any],
        roles_param: str | None,
    ) -> PushResult:
        """Bump generation under push lock and push target directly as a takeover."""
        with self._bridge.push_lock:
            with self._morph_lock:
                self._morph_gen += 1
                self._active_target = None
                if self._morph_cancel is not None:
                    self._morph_cancel.set()
            res = self._bridge.push_preset_locked(
                preset_id=preset_id,
                title=title,
                tokens=tokens,
                provenance=provenance,
                roles_param=roles_param,
                owner=ROULETTE_OWNER,
                if_epoch=None,
                verify=True,
            )
        if res.delivered and res.verified and res.tokens_matched is not False and target_emb is not None:
            with self._morph_lock:
                self._last_live_embedding = target_emb
                self._last_live_tokens = tokens
                self._last_live_preset_id = preset_id
        return res
