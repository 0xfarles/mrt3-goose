"""HTTP client for the local MRT3 Hello A2A bridge (`MrtBridgeServer`)."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from mrt3_goose.export.a2a_presets import (
    VALID_ROLES,
    atomic_write_json,
    build_preset_payload,
)

DEFAULT_A2A_BRIDGE_URL = "http://127.0.0.1:62422"
PUSH_TIMEOUT_SEC = 6.5


def default_http_get(url: str, timeout: float = 3.5) -> tuple[int, str]:
    req = Request(url, method="GET")
    try:
        with urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return int(exc.code), body
    except URLError as exc:
        raise ConnectionError(str(exc.reason)) from exc


@dataclass(frozen=True)
class BridgeStatus:
    """Typed snapshot returned by `BridgeClient.status()`."""

    reachable: bool
    connected: bool
    model: str
    roles: list[str]
    prompt: str
    prompt_id: str
    mulan_tokens: list[int] | None
    style_resolution: int | None
    prompt_epoch: int | None = None
    prompt_owner: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "reachable": self.reachable,
            "connected": self.connected,
            "model": self.model,
            "roles": list(self.roles),
            "prompt": self.prompt,
            "prompt_id": self.prompt_id,
            "mulan_tokens": self.mulan_tokens,
            "style_resolution": self.style_resolution,
        }
        if self.prompt_epoch is not None:
            out["prompt_epoch"] = self.prompt_epoch
            out["prompt_owner"] = self.prompt_owner
        return out


@dataclass(frozen=True)
class PushResult:
    """Outcome of a single preset push to `MrtBridgeServer`."""

    delivered: bool
    verified: bool
    applied_id: str
    tokens_matched: bool | None
    error: str
    superseded: bool = False
    prompt_epoch: int | None = None
    prompt_owner: str = ""


def tokens_match_prefix(mtoks: Any, written_tokens: list[int]) -> bool | None:
    """Compare the first up to 3 active (non-negative) live MusicCoCa tokens."""
    if not isinstance(mtoks, list):
        return None
    k_live = 0
    for x in mtoks:
        try:
            val = int(x)
        except (TypeError, ValueError):
            break
        if val < 0:
            break
        k_live += 1
    if k_live == 0:
        return False
    n = min(3, k_live, len(written_tokens))
    if n == 0:
        return False
    try:
        return [int(x) for x in mtoks[:n]] == [int(x) for x in written_tokens[:n]]
    except (TypeError, ValueError):
        return None


def _parse_optional_epoch(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


class BridgeClient:
    """Owns all HTTP communication and serialized preset pushes to `MrtBridgeServer`."""

    def __init__(
        self,
        *,
        bridge_url: str = DEFAULT_A2A_BRIDGE_URL,
        presets_dir: Path,
        http_get: Callable[[str, float], tuple[int, str]] | None = None,
        verify_poll_delay_sec: float = 0.15,
        verify_max_polls: int = 8,
    ) -> None:
        self.bridge_url = bridge_url.rstrip("/")
        self.presets_dir = Path(presets_dir)
        self.http_get = http_get or default_http_get
        self.verify_poll_delay_sec = max(0.0, float(verify_poll_delay_sec))
        self.verify_max_polls = max(0, int(verify_max_polls))
        self.push_lock = threading.Lock()
        self._seq_lock = threading.Lock()
        self._push_seq: int = 0

    def unique_push_title(self, base_title: str) -> str:
        with self._seq_lock:
            self._push_seq += 1
            seq = self._push_seq
        return f"{base_title} [#{seq}]"

    def status(self) -> BridgeStatus:
        """Probe the local Hello A2A bridge (`127.0.0.1:62422/api/status`)."""
        try:
            code, body = self.http_get(f"{self.bridge_url}/api/status", 0.8)
            data = json.loads(body) if body else {}
            state = data.get("state") or {}
            knobs = state.get("knobs") if isinstance(state.get("knobs"), dict) else {}
            raw_sr = knobs.get("style_resolution")
            style_resolution: int | None = None
            if raw_sr is not None:
                try:
                    sr_val = int(round(float(raw_sr)))
                    if 1 <= sr_val <= 12:
                        style_resolution = sr_val
                except (TypeError, ValueError):
                    style_resolution = None
            return BridgeStatus(
                reachable=200 <= code < 500,
                connected=bool(data.get("connected", False)),
                model=str(state.get("model", "")),
                roles=[r for r in (state.get("roles") or []) if r in VALID_ROLES],
                prompt=str(state.get("prompt", "")),
                prompt_id=str(state.get("promptId", "")),
                mulan_tokens=state.get("mulanTokens"),
                style_resolution=style_resolution,
                prompt_epoch=_parse_optional_epoch(data.get("prompt_epoch")),
                prompt_owner=str(data.get("prompt_owner") or ""),
            )
        except Exception:
            return BridgeStatus(
                reachable=False,
                connected=False,
                model="",
                roles=[],
                prompt="",
                prompt_id="",
                mulan_tokens=None,
                style_resolution=None,
                prompt_epoch=None,
                prompt_owner="",
            )

    def verify_preset_applied(
        self,
        preset_id: str,
        written_tokens: list[int],
        initial_reply: dict[str, Any],
        *,
        expected_title: str = "",
    ) -> tuple[bool, str, bool | None]:
        """Confirm Hello A2A loaded `preset_id` via id, unique title, and first 3 tokens."""

        def _check_state(state: dict[str, Any]) -> tuple[bool, str, bool | None]:
            pid = str(state.get("promptId") or "")
            reported_prompt = str(state.get("prompt") or "")
            tok_match = tokens_match_prefix(state.get("mulanTokens"), written_tokens)
            title_ok = (
                (not expected_title)
                or (not reported_prompt)
                or (reported_prompt == expected_title)
            )
            verified = (pid == preset_id) and title_ok and (tok_match is not False)
            return verified, pid, tok_match

        init_state = initial_reply.get("state")
        last_pid = ""
        last_tok_match: bool | None = None
        if isinstance(init_state, dict):
            matched, last_pid, tok_match = _check_state(init_state)
            if tok_match is not None:
                last_tok_match = tok_match
            if matched:
                return True, last_pid, last_tok_match

        for _ in range(self.verify_max_polls):
            if self.verify_poll_delay_sec > 0.0:
                time.sleep(self.verify_poll_delay_sec)
            st = self.status()
            if not st.reachable or not st.connected:
                break
            matched, last_pid, tok_match = _check_state(
                {
                    "promptId": st.prompt_id,
                    "prompt": st.prompt,
                    "mulanTokens": st.mulan_tokens,
                }
            )
            if tok_match is not None:
                last_tok_match = tok_match
            if matched:
                return True, last_pid, last_tok_match

        return False, last_pid, last_tok_match

    def push_preset_locked(
        self,
        *,
        preset_id: str,
        title: str,
        tokens: list[int],
        provenance: dict[str, Any],
        roles_param: str | None,
        owner: str | None = None,
        if_epoch: int | None = None,
        verify: bool = True,
    ) -> PushResult:
        """Atomically write `<preset_id>.json` and push to Hello A2A (caller holds `push_lock`)."""
        self.presets_dir.mkdir(parents=True, exist_ok=True)
        preset_path = self.presets_dir / f"{preset_id}.json"
        unique_title = self.unique_push_title(title)
        payload = build_preset_payload(
            title=unique_title,
            tokens=tokens,
            roles=VALID_ROLES,
            created=time.time(),
            provenance=provenance,
        )
        atomic_write_json(preset_path, payload)

        params: dict[str, str] = {"id": preset_id}
        if roles_param is not None:
            params["roles"] = roles_param
        if owner is not None and owner.strip():
            params["owner"] = owner.strip()
        if if_epoch is not None:
            params["if_epoch"] = str(int(if_epoch))
        url = f"{self.bridge_url}/api/preset?{urlencode(params)}"
        try:
            code, body = self.http_get(url, PUSH_TIMEOUT_SEC)
            reply = json.loads(body) if body else {}
            prompt_epoch = _parse_optional_epoch(reply.get("prompt_epoch"))
            prompt_owner = str(reply.get("prompt_owner") or "")
            superseded = (code == 412) or bool(reply.get("superseded", False))
            if superseded:
                return PushResult(
                    delivered=False,
                    verified=False,
                    applied_id="",
                    tokens_matched=None,
                    error=f"superseded by {prompt_owner}" if prompt_owner else "superseded",
                    superseded=True,
                    prompt_epoch=prompt_epoch,
                    prompt_owner=prompt_owner,
                )
            delivered = (code == 200) and bool(reply.get("ok", False))
            if not delivered:
                return PushResult(
                    delivered=False,
                    verified=False,
                    applied_id="",
                    tokens_matched=None,
                    error=str(reply.get("error") or f"HTTP {code}"),
                    superseded=False,
                    prompt_epoch=prompt_epoch,
                    prompt_owner=prompt_owner,
                )
            if not verify:
                return PushResult(
                    delivered=True,
                    verified=True,
                    applied_id=preset_id,
                    tokens_matched=None,
                    error="",
                    superseded=False,
                    prompt_epoch=prompt_epoch,
                    prompt_owner=prompt_owner,
                )
            verified, applied_id, matched = self.verify_preset_applied(
                preset_id, tokens, reply, expected_title=unique_title
            )
            return PushResult(
                delivered=True,
                verified=verified,
                applied_id=applied_id,
                tokens_matched=matched,
                error="",
                superseded=False,
                prompt_epoch=prompt_epoch,
                prompt_owner=prompt_owner,
            )
        except Exception as exc:
            return PushResult(
                delivered=False,
                verified=False,
                applied_id="",
                tokens_matched=None,
                error=str(exc),
                superseded=False,
                prompt_epoch=None,
                prompt_owner="",
            )

    def push_preset(
        self,
        *,
        preset_id: str,
        title: str,
        tokens: list[int],
        provenance: dict[str, Any],
        roles_param: str | None,
        owner: str | None = None,
        if_epoch: int | None = None,
        verify: bool = True,
    ) -> PushResult:
        """Atomically write `<preset_id>.json` and push it to Hello A2A via the bridge."""
        with self.push_lock:
            return self.push_preset_locked(
                preset_id=preset_id,
                title=title,
                tokens=tokens,
                provenance=provenance,
                roles_param=roles_param,
                owner=owner,
                if_epoch=if_epoch,
                verify=verify,
            )
