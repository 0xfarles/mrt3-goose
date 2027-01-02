"""Shared Apple Silicon MLX inference, real PRNG seeding, and batch-2 logit-guidance core.

Implements the measurement repairs identified in `DEEP_RESEARCH_REPORT.md`:
  1. Real MLX seeding by overwriting the exported uint32 `(1, 2)` PRNG key tensor inside
     `_initial_state` (typically `state_62`) with `mx.random.key(seed)` (batch=1) or
     `mx.stack([mx.random.key(seed + i) for i in range(2)])` (batch=2).
  2. Per-frame dynamic style-token schedules for mid-stream prompt switching (`t80_sec`).
  3. Batch=2 guitar-only classifier-free logit guidance on already-exported `.mlxfn` models
     (`signature_logit_guidance=true`), duplicating `signature_logit_guidance_batch_state_indices`
     along axis 0 and passing Row 2 with guitar tokens masked (`[-1] * 8`).
  4. Prompt gain scaling (`gain_db` or `target_rms_dbfs`) and windowed intensity metrics.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import stft

from mrt3_goose.audio import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    read_audio_stereo_48k,
    write_pcm_48k,
)
from mrt3_goose.export.following_metrics import FRAME_HOP_SAMPLES

logger = logging.getLogger(__name__)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via temp file + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_stem_window(
    slice_dir: Path,
    stem_names: tuple[str, ...],
    start_sec: float,
    dur_sec: float,
    *,
    gain_db: float = 0.0,
    target_rms_dbfs: float | None = None,
    peak_ceiling: float = 0.99,
) -> np.ndarray:
    """Load & sum 48 kHz stereo stems over `[start_sec, start_sec + dur_sec)` with gain."""
    n_start = int(round(start_sec * TARGET_SAMPLE_RATE))
    n_len = int(round(dur_sec * TARGET_SAMPLE_RATE))
    acc: np.ndarray | None = None
    for sname in stem_names:
        p = slice_dir / f"{sname}.flac"
        if not p.exists():
            p = slice_dir / f"{sname}.wav"
        arr, sr = read_audio_stereo_48k(p)
        assert sr == TARGET_SAMPLE_RATE
        assert arr.shape[0] >= n_start + n_len, (
            f"{p} too short ({arr.shape[0] / sr:.2f}s) for [{start_sec}, {start_sec + dur_sec}]"
        )
        seg = arr[n_start : n_start + n_len].astype(np.float64)
        acc = seg if acc is None else acc + seg
    assert acc is not None

    if target_rms_dbfs is not None:
        cur_rms = float(np.sqrt(np.mean(acc * acc)) + 1e-12)
        tgt_rms = 10.0 ** (float(target_rms_dbfs) / 20.0)
        acc = acc * (tgt_rms / cur_rms)
    if gain_db != 0.0:
        acc = acc * (10.0 ** (float(gain_db) / 20.0))

    peak = float(np.max(np.abs(acc)))
    if peak > peak_ceiling:
        acc = acc * (peak_ceiling / peak)
    return np.ascontiguousarray(acc, dtype=np.float32)


def compute_intensity_features(audio_48k: np.ndarray) -> dict[str, float]:
    """Compute loudness, spectral bands/centroid, and rhythmic onset intensity metrics."""
    x64 = audio_48k.astype(np.float64)
    rms_db = float(20.0 * np.log10(np.sqrt(np.mean(x64 * x64)) + 1e-12))
    peak_db = float(20.0 * np.log10(np.max(np.abs(x64)) + 1e-12))
    mono = np.mean(x64, axis=1)

    freqs, _, z = stft(
        mono,
        fs=TARGET_SAMPLE_RATE,
        window="hann",
        nperseg=4096,
        noverlap=4096 - FRAME_HOP_SAMPLES,
        boundary=None,
        padded=False,
    )
    mag = np.abs(z).astype(np.float64)
    pow_f = np.sum(mag * mag, axis=1)
    tot = float(np.sum(pow_f)) + 1e-12
    sub_pct = float(100.0 * np.sum(pow_f[freqs < 250.0]) / tot)
    mid_pct = float(100.0 * np.sum(pow_f[(freqs >= 250.0) & (freqs < 4000.0)]) / tot)
    hi_pct = float(100.0 * np.sum(pow_f[freqs >= 4000.0]) / tot)
    mid_db = rms_db + float(10.0 * np.log10(mid_pct / 100.0 + 1e-12))
    hi_db = rms_db + float(10.0 * np.log10(hi_pct / 100.0 + 1e-12))

    mag_sum_t = np.sum(mag, axis=0)
    active = mag_sum_t > 1e-6
    centroid_hz = (
        float(np.mean((freqs @ mag[:, active]) / mag_sum_t[active])) if np.any(active) else 0.0
    )

    o_mask = (freqs >= 100.0) & (freqs <= 8000.0)
    log_mag = np.log1p(100.0 * mag[o_mask, :])
    if log_mag.shape[1] >= 2:
        flux = np.mean(np.maximum(0.0, log_mag[:, 1:] - log_mag[:, :-1]), axis=0)
        flux_mean = float(np.mean(flux))
        flux_p90 = float(np.percentile(flux, 90))
        thresh = max(0.02, 1.5 * float(np.median(flux)))
        peaks = (flux[1:-1] > flux[:-2]) & (flux[1:-1] >= flux[2:]) & (flux[1:-1] > thresh)
        onset_rate_hz = float(np.sum(peaks) / max(1e-6, len(flux) / 25.0))
    else:
        flux_mean = flux_p90 = onset_rate_hz = 0.0

    return {
        "rms_dbfs": round(rms_db, 2),
        "peak_dbfs": round(peak_db, 2),
        "mid_250_4k_db": round(mid_db, 2),
        "hi_4k_plus_db": round(hi_db, 2),
        "sub_pct": round(sub_pct, 1),
        "mid_pct": round(mid_pct, 1),
        "hi_pct": round(hi_pct, 1),
        "centroid_hz": round(centroid_hz, 1),
        "onset_flux_mean": round(flux_mean, 4),
        "onset_flux_p90": round(flux_p90, 4),
        "onset_rate_hz": round(onset_rate_hz, 2),
    }


def compute_windowed_intensity(
    audio_48k: np.ndarray, *, window_sec: float = 5.0
) -> list[dict[str, float]]:
    """Compute intensity metrics in non-overlapping `window_sec` slices across a clip."""
    win_n = int(round(window_sec * TARGET_SAMPLE_RATE))
    out: list[dict[str, float]] = []
    pos = 0
    while pos + win_n <= audio_48k.shape[0]:
        feats = compute_intensity_features(audio_48k[pos : pos + win_n])
        out.append(
            {
                "t_sec": round(pos / float(TARGET_SAMPLE_RATE), 1),
                "rms_dbfs": feats["rms_dbfs"],
                "mid_250_4k_db": feats["mid_250_4k_db"],
                "onset_rate_hz": feats["onset_rate_hz"],
            }
        )
        pos += win_n
    return out


def find_prng_state_index(state_list: list[Any]) -> int:
    """Locate the unique `uint32` `(1, 2)` PRNG key tensor inside exported MLX state."""
    import mlx.core as mx

    matches = [
        i
        for i, arr in enumerate(state_list)
        if getattr(arr, "dtype", None) == mx.uint32 and tuple(arr.shape) == (1, 2)
    ]
    assert len(matches) == 1, (
        f"Expected exactly 1 uint32 (1, 2) PRNG state tensor, found indices {matches}."
    )
    return int(matches[0])


def parse_batch_state_indices(metadata: dict[str, str]) -> list[int]:
    """Parse `signature_logit_guidance_batch_state_indices` CSV from exported metadata."""
    assert metadata.get("signature_logit_guidance") == "true", (
        "Model was not exported with signature_logit_guidance=true."
    )
    csv = metadata.get("signature_logit_guidance_batch_state_indices", "")
    indices = [int(tok.strip()) for tok in csv.split(",") if tok.strip()]
    assert indices, "Empty signature_logit_guidance_batch_state_indices metadata."
    return indices


def expected_prng_key_u32(seed: int) -> list[int]:
    """Exact uint32 `(1, 2)` key produced by `mx.random.key(int(seed))` (pure CPU, no Metal)."""
    s = int(seed)
    assert not isinstance(seed, bool) and 0 <= s < (1 << 64), (
        f"MLX uint64 seed out of range: {seed}"
    )
    return [int((s >> 32) & 0xFFFFFFFF), int(s & 0xFFFFFFFF)]


def seed_initial_state(
    initial_state: list[Any],
    seed: int,
    *,
    batch_size: int = 1,
    batch_state_indices: list[int] | None = None,
) -> tuple[list[Any], int]:
    """Return a freshly seeded MLX state list (batch=1 or batch=2) and the PRNG state index."""
    import mlx.core as mx

    prng_idx = find_prng_state_index(initial_state)
    state = list(initial_state)
    if batch_size == 1:
        key = mx.random.key(int(seed)).reshape(1, 2).astype(mx.uint32)
        state[prng_idx] = key
    elif batch_size == 2:
        assert batch_state_indices is not None, "batch_state_indices required for batch_size=2."
        for idx in batch_state_indices:
            state[idx] = mx.concatenate([state[idx], state[idx]], axis=0)
        key_b2 = mx.stack(
            [mx.random.key(int(seed) + i).reshape(2) for i in range(2)], axis=0
        ).astype(mx.uint32)
        assert tuple(key_b2.shape) == (2, 2), key_b2.shape
        state[prng_idx] = key_b2
    else:
        raise ValueError(f"Unsupported batch_size={batch_size}; expected 1 or 2.")
    return state, prng_idx


RENDER_CACHE_SCHEMA_VERSION = 1


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256_array(arr: np.ndarray) -> str:
    c = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(f"{c.dtype}:{c.shape}:".encode())
    h.update(c.tobytes())
    return h.hexdigest()


class FrontierMlxRunner:
    """Caches MLX models, encoded guitar tokens, and style embeddings with real PRNG seeding."""

    def __init__(self, magenta_home: Path | None = None) -> None:
        self.magenta_home = magenta_home
        self._systems: dict[tuple[str, float], Any] = {}
        self._encoded_cache: dict[str, np.ndarray] = {}
        self._style_cache: dict[tuple[str, str], Any] = {}

    def _model_file_fingerprint(self, mlxfn_name: str) -> dict[str, int] | None:
        try:
            if self.magenta_home is not None:
                models_root = Path(self.magenta_home) / "models"
            else:
                from magenta_rt import paths as mrt_paths

                models_root = Path(mrt_paths.models_dir())
            p = models_root / mlxfn_name / f"{mlxfn_name}.mlxfn"
            if p.is_file():
                st = p.stat()
                return {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
        except Exception:
            pass
        return None

    def get_system(self, mlxfn_name: str, dad_alpha: float) -> Any:
        key = (mlxfn_name, round(float(dad_alpha), 4))
        if key not in self._systems:
            from magenta_rt import MagentaRTA2AMlxfn
            from magenta_rt import paths as mrt_paths

            if self.magenta_home is not None:
                mrt_paths.set_magenta_home(self.magenta_home)

            logger.info("Loading MLX model %s (dad_alpha=%.2f)...", mlxfn_name, dad_alpha)
            self._systems[key] = MagentaRTA2AMlxfn(
                size="mrt3_base",
                mlxfn_name=mlxfn_name,
                temperature=1.0,
                top_k=30,
                dad_alpha=float(dad_alpha),
                cfg_scales={"musiccoca": 1.4, "audio": 0.6, "role": 3.6},
            )
        return self._systems[key]

    def encode_guitar_tokens(
        self, clip_key: str, guitar_48k: np.ndarray, any_mrt: Any
    ) -> np.ndarray:
        if clip_key not in self._encoded_cache:
            from magenta_rt import audio as mrt_audio
            from magenta_rt.mlx.system import A2AStreamState

            wf = mrt_audio.Waveform(
                np.ascontiguousarray(guitar_48k, dtype=np.float32), TARGET_SAMPLE_RATE
            )
            st = A2AStreamState(model_state=list(any_mrt._initial_state))
            toks = any_mrt._encode_stream(wf, st)
            assert toks.ndim == 2 and toks.shape[1] == 8, toks.shape
            self._encoded_cache[clip_key] = toks
        return self._encoded_cache[clip_key]

    def get_style(
        self,
        style_key: str,
        mrt: Any,
        *,
        text: str | None = None,
        audio_48k: np.ndarray | None = None,
    ) -> Any:
        cache_key = (mrt.metadata.get("signature_cond_size", "21"), style_key)
        if cache_key not in self._style_cache:
            from magenta_rt import audio as mrt_audio

            if audio_48k is not None:
                wf = mrt_audio.Waveform(
                    np.ascontiguousarray(audio_48k, dtype=np.float32), TARGET_SAMPLE_RATE
                )
                self._style_cache[cache_key] = mrt.embed_style(wf)
            elif text is not None:
                self._style_cache[cache_key] = mrt.embed_style(text, use_mapper=False)
            else:
                self._style_cache[cache_key] = None
        return self._style_cache[cache_key]

    def _resolve_style_manifest_hash(
        self,
        *,
        mlxfn_name: str,
        dad_alpha: float,
        style: Any,
        style_tokens_per_frame: list[list[int]] | None,
        style_rvq_levels: int,
    ) -> str:
        if style_tokens_per_frame is not None:
            return _sha256_json(style_tokens_per_frame)
        if style is None:
            return "none"
        if isinstance(style, (list, tuple)):
            return _sha256_json([int(x) for x in style[: max(0, style_rvq_levels)]])
        if isinstance(style, np.ndarray):
            return _sha256_array(style)
        tok_attr = getattr(style, "tokens", None)
        if tok_attr is not None:
            arr = np.asarray(tok_attr)
            return _sha256_array(arr[: max(0, style_rvq_levels)])
        emb_attr = getattr(style, "embedding", None)
        if emb_attr is not None:
            return _sha256_array(np.asarray(emb_attr))
        mrt = self.get_system(mlxfn_name, dad_alpha)
        return _sha256_json(mrt._style_tokens(style, style_rvq_levels))

    def render_batch1(
        self,
        *,
        mlxfn_name: str,
        dad_alpha: float,
        guitar_tokens: np.ndarray,
        style: Any = None,
        style_tokens_per_frame: list[list[int]] | None = None,
        role: str = "bass+drums+other",
        role_per_frame: list[str | None] | None = None,
        cfg_scales: dict[str, float],
        cfg_scales_per_frame: list[dict[str, float]] | None = None,
        temperature: float = 1.0,
        top_k: int = 30,
        seed: int,
        style_rvq_levels: int = 4,
        out_wav_path: Path,
        out_q0_path: Path,
        out_all_tokens_path: Path | None = None,
        out_call_trace_path: Path | None = None,
        overwrite: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, bool, float]:
        """Batch-1 MLX render with real `state_62` PRNG seeding, schedules, and cache manifest."""
        num_frames = int(guitar_tokens.shape[0])
        if style_tokens_per_frame is not None:
            assert len(style_tokens_per_frame) == num_frames
        if role_per_frame is not None:
            assert len(role_per_frame) == num_frames
        if cfg_scales_per_frame is not None:
            assert len(cfg_scales_per_frame) == num_frames

        expected_meta = {
            "schema_version": RENDER_CACHE_SCHEMA_VERSION,
            "mode": "batch1",
            "mlxfn_name": str(mlxfn_name),
            "model_file": self._model_file_fingerprint(mlxfn_name),
            "num_frames": num_frames,
            "dad_alpha": round(float(dad_alpha), 6),
            "temperature": round(float(temperature), 6),
            "top_k": int(top_k),
            "seed": int(seed),
            "style_rvq_levels": int(style_rvq_levels),
            "role": str(role) if role_per_frame is None else None,
            "role_schedule_sha256": (
                _sha256_json(role_per_frame) if role_per_frame is not None else None
            ),
            "cfg_scales": (
                {k: round(float(v), 6) for k, v in sorted(cfg_scales.items())}
                if cfg_scales_per_frame is None
                else None
            ),
            "cfg_schedule_sha256": (
                _sha256_json(cfg_scales_per_frame) if cfg_scales_per_frame is not None else None
            ),
            "guitar_tokens_sha256": _sha256_array(np.asarray(guitar_tokens[:, :8], dtype=np.int32)),
            "style_sha256": self._resolve_style_manifest_hash(
                mlxfn_name=mlxfn_name,
                dad_alpha=dad_alpha,
                style=style,
                style_tokens_per_frame=style_tokens_per_frame,
                style_rvq_levels=style_rvq_levels,
            ),
        }
        meta_path = out_q0_path.with_suffix(out_q0_path.suffix + ".meta.json")
        need_all_toks = out_all_tokens_path is not None

        if (
            not overwrite
            and out_wav_path.exists()
            and out_q0_path.exists()
            and meta_path.exists()
            and (not need_all_toks or out_all_tokens_path.exists())
        ):
            try:
                saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if saved_meta == expected_meta:
                    wav, sr = read_audio_stereo_48k(out_wav_path)
                    q0 = np.load(out_q0_path).astype(np.int32)
                    all_ok = True
                    if need_all_toks and out_all_tokens_path is not None:
                        all_t = np.load(out_all_tokens_path)
                        all_ok = all_t.shape[0] == num_frames and all_t.ndim == 2
                    if (
                        sr == TARGET_SAMPLE_RATE
                        and q0.shape == (num_frames,)
                        and wav.shape == (num_frames * FRAME_HOP_SAMPLES, TARGET_CHANNELS)
                        and all_ok
                    ):
                        return wav, q0, True, 0.0
                    logger.warning(
                        "Invalidating render cache %s: shape/length mismatch (q0=%s wav=%s).",
                        out_q0_path,
                        q0.shape,
                        wav.shape,
                    )
                else:
                    logger.warning(
                        "Invalidating render cache %s: manifest mismatch for %s.",
                        out_q0_path,
                        mlxfn_name,
                    )
            except Exception as exc:
                logger.warning("Invalidating corrupt render cache %s (%s).", out_q0_path, exc)

        import mlx.core as mx
        from magenta_rt.config import INPUT_SPECTROSTREAM, MUSICCOCA, ROLE, ROLE_NAMES

        mrt = self.get_system(mlxfn_name, dad_alpha)
        assert mrt._output_tokens, f"{mlxfn_name} was exported without output_tokens=true"

        state, prng_idx = seed_initial_state(mrt._initial_state, seed=seed, batch_size=1)
        prng_key_u32 = [int(x) for x in np.asarray(state[prng_idx], dtype=np.uint32).reshape(-1)]
        exp_key = expected_prng_key_u32(seed)
        assert prng_key_u32 == exp_key, (
            f"Seeded PRNG key {prng_key_u32} != expected {exp_key} for seed={seed}"
        )
        fixed_style_toks = (
            None
            if style_tokens_per_frame is not None
            else mrt._style_tokens(style, style_rvq_levels)
        )

        def _encode_role_tok(r_name: str | None) -> list[int] | None:
            if r_name is None or r_name.strip().lower() == "auto":
                return None
            return [ROLE_NAMES.index(r_name)]

        fixed_role_tok = _encode_role_tok(role) if role_per_frame is None else None
        has_dad = str(mrt.metadata.get("signature_has_dad_alpha", "false")).lower() == "true"
        scale_offset = 4 if has_dad else 3

        audio_frames: list[np.ndarray] = []
        q0_tokens: list[int] = []
        all_tokens: list[np.ndarray] = []
        packed_cond_rows: list[np.ndarray] = []
        observed_scalars_by_step: dict[str, dict[str, Any]] = {}
        t0 = time.perf_counter()
        for t_idx in range(num_frames):
            conditioning: dict[str, Any] = {
                MUSICCOCA.key: (
                    style_tokens_per_frame[t_idx]
                    if style_tokens_per_frame is not None
                    else fixed_style_toks
                ),
                INPUT_SPECTROSTREAM.key: [int(v) for v in guitar_tokens[t_idx, :8]],
            }
            cur_role_tok = (
                _encode_role_tok(role_per_frame[t_idx])
                if role_per_frame is not None
                else fixed_role_tok
            )
            if cur_role_tok is not None:
                conditioning[ROLE.key] = cur_role_tok
            cur_cfg = (
                cfg_scales_per_frame[t_idx] if cfg_scales_per_frame is not None else cfg_scales
            )
            args = mrt._build_mlxfn_args(conditioning, cur_cfg, float(temperature), int(top_k))
            if out_call_trace_path is not None:
                raw_packed = np.asarray(args[0])
                assert np.issubdtype(raw_packed.dtype, np.integer), (
                    f"Step {t_idx} args[0] must have integer dtype, got {raw_packed.dtype}"
                )
                assert raw_packed.shape == (1, 1, 21), (
                    f"Step {t_idx} args[0] expected shape (1, 1, 21), got {raw_packed.shape}"
                )
                packed_row = np.asarray(raw_packed, dtype=np.int32).reshape(21)
                packed_cond_rows.append(packed_row)
                observed_scalars_by_step[str(t_idx)] = {
                    "temperature": round(float(np.asarray(args[1]).reshape(-1)[0]), 6),
                    "top_k": int(round(float(np.asarray(args[2]).reshape(-1)[0]))),
                    "dad_alpha": (
                        round(float(np.asarray(args[3]).reshape(-1)[0]), 6)
                        if has_dad
                        else None
                    ),
                    "musiccoca": round(
                        float(np.asarray(args[scale_offset + 0]).reshape(-1)[0]), 6
                    ),
                    "audio": round(
                        float(np.asarray(args[scale_offset + 1]).reshape(-1)[0]), 6
                    ),
                    "role": round(
                        float(np.asarray(args[scale_offset + 2]).reshape(-1)[0]), 6
                    ),
                }
            outputs = mrt._fn(args + state)
            mx.eval(outputs)
            audio_frames.append(np.array(outputs[0]))
            tok_flat = np.array(outputs[1], dtype=np.int32).reshape(-1)
            q0_tokens.append(int(tok_flat[0]))
            if need_all_toks:
                all_tokens.append(tok_flat)
            state = list(outputs[mrt._num_extra_outputs :])
        elapsed = time.perf_counter() - t0

        samples = np.concatenate(audio_frames, axis=-1)[0].T
        wav = np.ascontiguousarray(samples.astype(np.float32) / 32768.0, dtype=np.float32)
        q0 = np.asarray(q0_tokens, dtype=np.int32)
        assert wav.ndim == 2 and wav.shape == (num_frames * FRAME_HOP_SAMPLES, TARGET_CHANNELS)
        assert int(q0.min()) >= 0 and int(q0.max()) < 1024

        out_wav_path.parent.mkdir(parents=True, exist_ok=True)
        out_q0_path.parent.mkdir(parents=True, exist_ok=True)
        write_pcm_48k(out_wav_path, wav, subtype="PCM_16")
        np.save(out_q0_path, q0)
        if need_all_toks and out_all_tokens_path is not None:
            all_arr = np.stack(all_tokens, axis=0).astype(np.int32)
            assert int(all_arr.min()) >= 0 and int(all_arr.max()) < 1024
            out_all_tokens_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(out_all_tokens_path, all_arr)
        if out_call_trace_path is not None:
            packed_arr = np.stack(packed_cond_rows, axis=0).astype(np.int32)
            packed_npy_path = out_call_trace_path.with_suffix(".packed.npy")
            out_call_trace_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(packed_npy_path, packed_arr)
            atomic_write_json(
                out_call_trace_path,
                {
                    "schema": "mrt3.mlx.call_trace.v1",
                    "num_frames": num_frames,
                    "seed": int(seed),
                    "prng_state_index": int(prng_idx),
                    "prng_key_u32": prng_key_u32,
                    "packed_cond_shape": list(packed_arr.shape),
                    "packed_cond_sha256": _sha256_array(packed_arr),
                    "packed_cond_npy_name": packed_npy_path.name,
                    "scale_offset": scale_offset,
                    "signature_has_dad_alpha": has_dad,
                    "observed_scalars_sha256": _sha256_json(observed_scalars_by_step),
                    "observed_scalars_by_step": observed_scalars_by_step,
                },
            )
        atomic_write_json(meta_path, expected_meta)
        return wav, q0, False, elapsed

    def render_batch2_guitar_cfg(
        self,
        *,
        mlxfn_name: str,
        dad_alpha: float,
        guitar_tokens: np.ndarray,
        style: Any,
        role: str = "bass+drums+other",
        cfg_scales: dict[str, float],
        coarse_style: float,
        fine_style: float,
        cutoff: float = 3.0,
        seed: int,
        style_rvq_levels: int = 4,
        out_wav_path: Path,
        out_q0_path: Path,
        overwrite: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, bool, dict[str, float]]:
        """Batch-2 logit guidance where Row 1 sees real guitar and Row 2 masks guitar (`[-1]*8`).

        In `depthformer._apply_logit_guidance`, weight `w = -s` gives ordinary CFG
        `(1 + s) * log p(cond) - s * log p(neg)`. Pass `coarse_style = fine_style = -s`
        (clipped to `[-1.5, 1.5]`) to extrapolate away from the no-guitar prediction.
        """
        num_frames = int(guitar_tokens.shape[0])
        expected_b2_meta = {
            "schema_version": RENDER_CACHE_SCHEMA_VERSION,
            "mode": "batch2_guitar_cfg",
            "mlxfn_name": str(mlxfn_name),
            "model_file": self._model_file_fingerprint(mlxfn_name),
            "num_frames": num_frames,
            "dad_alpha": round(float(dad_alpha), 6),
            "role": str(role),
            "cfg_scales": {k: round(float(v), 6) for k, v in sorted(cfg_scales.items())},
            "coarse_style": round(float(coarse_style), 6),
            "fine_style": round(float(fine_style), 6),
            "cutoff": round(float(cutoff), 6),
            "seed": int(seed),
            "style_rvq_levels": int(style_rvq_levels),
            "guitar_tokens_sha256": _sha256_array(np.asarray(guitar_tokens[:, :8], dtype=np.int32)),
            "style_sha256": self._resolve_style_manifest_hash(
                mlxfn_name=mlxfn_name,
                dad_alpha=dad_alpha,
                style=style,
                style_tokens_per_frame=None,
                style_rvq_levels=style_rvq_levels,
            ),
        }
        meta_path = out_q0_path.with_suffix(".timing.json")
        manifest_path = out_q0_path.with_suffix(out_q0_path.suffix + ".meta.json")
        if (
            not overwrite
            and out_wav_path.exists()
            and out_q0_path.exists()
            and meta_path.exists()
            and manifest_path.exists()
        ):
            try:
                if json.loads(manifest_path.read_text(encoding="utf-8")) == expected_b2_meta:
                    wav, sr = read_audio_stereo_48k(out_wav_path)
                    q0 = np.load(out_q0_path).astype(np.int32)
                    if (
                        sr == TARGET_SAMPLE_RATE
                        and q0.shape == (num_frames,)
                        and wav.shape == (num_frames * FRAME_HOP_SAMPLES, TARGET_CHANNELS)
                    ):
                        timing = json.loads(meta_path.read_text(encoding="utf-8"))
                        return wav, q0, True, timing
            except Exception as exc:
                logger.warning(
                    "Invalidating corrupt batch2 render cache %s (%s).", out_q0_path, exc
                )

        import mlx.core as mx
        from magenta_rt.config import ROLE_NAMES

        mrt = self.get_system(mlxfn_name, dad_alpha)
        assert mrt._output_tokens, f"{mlxfn_name} was exported without output_tokens=true"
        batch_indices = parse_batch_state_indices(mrt.metadata)
        state, _ = seed_initial_state(
            mrt._initial_state,
            seed=seed,
            batch_size=2,
            batch_state_indices=batch_indices,
        )

        # Verify exact export contract (matching HelloA2aProcessor.mm:330-405 & export.py:389-407)
        sig_has_dad = mrt.metadata.get("signature_has_dad_alpha") == "true"
        sig_num_scales = int(mrt.metadata.get("signature_num_float_scales", "3"))
        sig_num_negs = int(mrt.metadata.get("signature_num_negative_inputs", "0"))
        assert sig_num_negs == 0, (
            f"Expected 0 explicit negatives in logit-guidance export, got {sig_num_negs}."
        )
        token_offset = int(mrt._TOKEN_OFFSET)

        style_toks = mrt._style_tokens(style, style_rvq_levels)
        role_tok = [ROLE_NAMES.index(role)]
        masked_guitar = [-1] * 8

        t_arr = mx.array([1.0], dtype=mx.float32)
        k_arr = mx.array([30], dtype=mx.int32)
        dad_arr = mx.array([float(dad_alpha)], dtype=mx.float32)
        s_mc = mx.array([float(cfg_scales.get("musiccoca", 0.0))] * 2, dtype=mx.float32)
        s_au = mx.array([float(cfg_scales.get("audio", 0.0))] * 2, dtype=mx.float32)
        s_ro = mx.array([float(cfg_scales.get("role", 0.0))] * 2, dtype=mx.float32)
        coarse_arr = mx.array([float(coarse_style)], dtype=mx.float32)
        fine_arr = mx.array([float(fine_style)], dtype=mx.float32)
        cutoff_arr = mx.array([float(cutoff)], dtype=mx.float32)
        forced_arr = mx.full((1, mrt._rvq_depth), -1, dtype=mx.int32)

        audio_frames: list[np.ndarray] = []
        q0_tokens: list[int] = []
        step_ms: list[float] = []
        t_start = time.perf_counter()

        for t_idx in range(guitar_tokens.shape[0]):
            row1 = style_toks + [int(v) for v in guitar_tokens[t_idx, :8]] + role_tok
            row2 = style_toks + masked_guitar + role_tok
            cond_np = np.asarray([row1, row2], dtype=np.int32) + token_offset
            cond_mx = mx.array(cond_np.reshape(2, 1, -1), dtype=mx.int32)

            args: list[Any] = [cond_mx, t_arr, k_arr]
            if sig_has_dad:
                args.append(dad_arr)
            if sig_num_scales >= 1:
                args.append(s_mc)
            if sig_num_scales >= 2:
                args.append(s_au)
            if sig_num_scales >= 3:
                args.append(s_ro)
            args.extend([coarse_arr, fine_arr, cutoff_arr, forced_arr])

            ts0 = time.perf_counter()
            outputs = mrt._fn(args + state)
            mx.eval(outputs)
            step_ms.append((time.perf_counter() - ts0) * 1000.0)

            audio_frames.append(np.array(outputs[0]))
            tok_flat = np.array(outputs[1]).reshape(-1)
            q0_tokens.append(int(tok_flat[0]))
            state = list(outputs[mrt._num_extra_outputs :])

        total_sec = time.perf_counter() - t_start
        samples = np.concatenate(audio_frames, axis=-1)[0].T
        wav = np.ascontiguousarray(samples.astype(np.float32) / 32768.0, dtype=np.float32)
        q0 = np.asarray(q0_tokens, dtype=np.int32)
        assert wav.ndim == 2 and wav.shape[1] == TARGET_CHANNELS
        assert int(q0.min()) >= 0 and int(q0.max()) < 1024

        # Drop first 5 warmup steps when computing p95 steady step latency
        steady_ms = step_ms[5:] if len(step_ms) > 10 else step_ms
        timing = {
            "total_sec": round(total_sec, 2),
            "mean_step_ms": round(float(np.mean(steady_ms)), 2),
            "p95_step_ms": round(float(np.percentile(steady_ms, 95)), 2),
            "max_step_ms": round(float(np.max(steady_ms)), 2),
        }

        out_wav_path.parent.mkdir(parents=True, exist_ok=True)
        out_q0_path.parent.mkdir(parents=True, exist_ok=True)
        write_pcm_48k(out_wav_path, wav, subtype="PCM_16")
        np.save(out_q0_path, q0)
        atomic_write_json(meta_path, timing)
        atomic_write_json(manifest_path, expected_b2_meta)
        return wav, q0, False, timing
