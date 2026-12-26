"""Frozen SpectroStream (MLX + JAX) and MusicCoCa codec wrappers for offline sharding.

Enforces AGENTS.md invariants:
- Strictly accepts canonical 48 kHz 2-channel stereo float32 arrays (no librosa.load()).
- Resamples 48 kHz stereo -> 16 kHz mono for MusicCoCa using soxr VHQ (never librosa).
- Dual-backend SpectroStream:
  * `mlx`: Apple Silicon step encoder (.mlxfn) with 1-frame flush alignment.
  * `jax`: Linux CUDA / CPU layer encoder (`SpectroStream.waveform_to_codes`).
"""

from __future__ import annotations

import logging
import platform
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import soxr

from mrt3_goose.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE
from mrt3_goose.tokenize.alignment import (
    CODEBOOK_SIZE,
    FRAME_SAMPLES,
    STYLE_RVQ_LEVELS,
    TARGET_RVQ_LEVELS,
)

logger = logging.getLogger(__name__)

MUSICCOCA_SAMPLE_RATE = 16_000


def _validate_48k_stereo(audio_48k_stereo: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio_48k_stereo, dtype=np.float32)
    assert arr.ndim == 2 and arr.shape[1] == TARGET_CHANNELS, (
        f"Expected 48 kHz stereo audio shape (N, {TARGET_CHANNELS}), got {arr.shape}"
    )
    assert arr.shape[0] >= FRAME_SAMPLES, (
        f"Audio too short ({arr.shape[0]} samples); "
        f"need at least 1 frame ({FRAME_SAMPLES} samples)."
    )
    assert np.isfinite(arr).all(), "Audio contains NaN or Inf values."
    return np.ascontiguousarray(arr, dtype=np.float32)


def resolve_codec_backend(backend: str = "auto") -> str:
    """Resolve `auto` to `mlx` on Apple Silicon arm64 (when mlx is importable) else `jax`."""
    if backend in ("mlx", "jax"):
        return backend
    if backend != "auto":
        raise ValueError(f"Unsupported backend '{backend}'. Expected 'auto', 'mlx', or 'jax'.")
    if sys.platform == "darwin" and platform.machine() == "arm64":
        try:
            import mlx.core  # noqa: F401

            return "mlx"
        except ImportError:
            logger.info("mlx unavailable on macOS arm64; falling back to jax codec backend.")
    return "jax"


def _resolve_magenta_home(magenta_home: Path | None = None) -> Path:
    if magenta_home is not None:
        return Path(magenta_home).expanduser()
    from magenta_rt import paths as mrt_paths

    return Path(mrt_paths.magenta_home())


@runtime_checkable
class SpectroStreamEncoderProtocol(Protocol):
    """Protocol for frozen 48 kHz stereo -> 25 Hz RVQ SpectroStream encoders."""

    backend_name: str

    def encode(
        self,
        audio_48k_stereo: np.ndarray,
        *,
        num_rvq: int = TARGET_RVQ_LEVELS,
    ) -> np.ndarray:
        """Encode `(N, 2)` 48 kHz stereo float32 audio into `(N // 1920, num_rvq)` uint16 codes."""
        ...


@runtime_checkable
class StyleEncoderProtocol(Protocol):
    """Protocol for frozen MusicCoCa style encoders."""

    def encode_audio_windows(
        self,
        audio_48k_stereo: np.ndarray,
        *,
        clip_sec: float = 10.0,
        hop_sec: float = 5.0,
    ) -> np.ndarray:
        """Encode 48 kHz stereo accompaniment into `(W, 12)` uint16 MusicCoCa style tokens."""
        ...

    def encode_text(
        self,
        text: str,
        *,
        use_mapper: bool = True,
        seed: int = 0,
    ) -> np.ndarray:
        """Encode a text prompt into `(12,)` uint16 MusicCoCa style tokens."""
        ...


class MLXSpectroStreamEncoder:
    """Apple Silicon MLX step-encoder wrapper (`spectrostream_encoder_step.mlxfn`)."""

    backend_name: str = "mlx"

    def __init__(
        self,
        encoder_path: Path | None = None,
        *,
        magenta_home: Path | None = None,
    ) -> None:
        if encoder_path is None:
            home = _resolve_magenta_home(magenta_home)
            encoder_path = (
                home / "resources" / "spectrostream" / "spectrostream_encoder_step.mlxfn"
            )
        self.encoder_path = Path(encoder_path)
        self._encoder_fn = None
        self._initial_state = None

    def _ensure_loaded(self) -> None:
        if self._encoder_fn is not None:
            return
        if not self.encoder_path.exists():
            raise FileNotFoundError(
                f"MLX SpectroStream step encoder not found at {self.encoder_path}. "
                "Run `mrt models init --a2a` or pass --encoder-weights explicitly."
            )
        state_path = Path(str(self.encoder_path).replace(".mlxfn", "_state.safetensors"))
        if not state_path.exists():
            raise FileNotFoundError(
                f"MLX SpectroStream encoder state not found at {state_path}."
            )
        from magenta_rt.mlx.spectrostream.encode import load_step_encoder

        self._encoder_fn, self._initial_state = load_step_encoder(self.encoder_path)

    def encode(
        self,
        audio_48k_stereo: np.ndarray,
        *,
        num_rvq: int = TARGET_RVQ_LEVELS,
    ) -> np.ndarray:
        assert 1 <= num_rvq <= 64, f"Invalid num_rvq={num_rvq}"
        audio = _validate_48k_stereo(audio_48k_stereo)
        num_frames = audio.shape[0] // FRAME_SAMPLES
        trimmed = np.ascontiguousarray(audio[: num_frames * FRAME_SAMPLES], dtype=np.float32)

        self._ensure_loaded()
        from magenta_rt.mlx.spectrostream.encode import encode_audio

        codes = encode_audio(trimmed, self._encoder_fn, self._initial_state)
        assert codes.ndim == 2 and codes.shape[0] == num_frames, (
            f"Expected ({num_frames}, Q) codes from MLX encoder, got {codes.shape}"
        )
        assert codes.shape[1] >= num_rvq, (
            f"MLX encoder returned only {codes.shape[1]} RVQ levels, requested {num_rvq}"
        )
        out = np.asarray(codes[:, :num_rvq], dtype=np.int32)
        assert int(out.min()) >= 0 and int(out.max()) < CODEBOOK_SIZE, (
            f"MLX SpectroStream tokens out of [0, {CODEBOOK_SIZE - 1}]: "
            f"min={out.min()}, max={out.max()}"
        )
        return np.ascontiguousarray(out, dtype=np.uint16)


class JAXSpectroStreamEncoder:
    """JAX/Flax layer-encoder wrapper (`SpectroStream.waveform_to_codes`) for CUDA/CPU."""

    backend_name: str = "jax"

    def __init__(
        self,
        encoder_weights_path: Path | None = None,
        quantizer_weights_path: Path | None = None,
        *,
        magenta_home: Path | None = None,
        encoded_truncation_level: int = TARGET_RVQ_LEVELS,
        chunk_frames: int = 1000,
    ) -> None:
        home = _resolve_magenta_home(magenta_home)
        if encoder_weights_path is None:
            encoder_weights_path = home / "resources" / "spectrostream" / "encoder.safetensors"
        self.encoder_weights_path = Path(encoder_weights_path)
        self.quantizer_weights_path = (
            Path(quantizer_weights_path) if quantizer_weights_path is not None else None
        )
        self.magenta_home = home
        self.encoded_truncation_level = int(encoded_truncation_level)
        self.chunk_frames = int(chunk_frames)
        self._model = None
        self._params = None
        self._jit_encode = None

    def _resolve_quantizer_path(self) -> Path:
        if self.quantizer_weights_path is not None:
            if not self.quantizer_weights_path.exists():
                raise FileNotFoundError(
                    f"Quantizer weights not found at {self.quantizer_weights_path}"
                )
            return self.quantizer_weights_path
        candidates = [
            self.encoder_weights_path.parent / "quantizer.safetensors",
            self.magenta_home / "checkpoints" / "mrt3_base.safetensors",
            self.encoder_weights_path.parent / "decoder.safetensors",
        ]
        for cand in candidates:
            if cand.exists():
                return cand
        raise FileNotFoundError(
            "Could not locate SpectroStream quantizer embeddings. Checked: "
            + ", ".join(str(c) for c in candidates)
            + ". Pass --checkpoint or quantizer_weights_path explicitly."
        )

    @staticmethod
    def _extract_subtree(flat_weights: dict[str, np.ndarray], prefixes: tuple[str, ...]) -> dict:
        import flax.traverse_util as flaxtu

        for prefix in prefixes:
            matched = {
                tuple(k[len(prefix) :].split("/")): v
                for k, v in flat_weights.items()
                if k.startswith(prefix)
            }
            if matched:
                return flaxtu.unflatten_dict(matched)
        raise KeyError(
            f"None of expected key prefixes {prefixes} found in safetensors file."
        )

    def _ensure_loaded(self) -> None:
        if self._jit_encode is not None:
            return
        if not self.encoder_weights_path.exists():
            raise FileNotFoundError(
                f"JAX SpectroStream encoder weights not found at {self.encoder_weights_path}. "
                "Run `mrt models init --a2a` or pass --encoder-weights explicitly."
            )

        import jax
        import jax.numpy as jnp
        import safetensors.flax as safetensors_flax
        import sequence_layers.jax as sl
        from magenta_rt.jax import spectrostream as jax_ss
        from sequence_layers.jax import signal as sl_signal

        cfg = jax_ss.stft_spectrostream_40ms_generic_48khz_stereo_config(
            rvq_truncation_level=self.encoded_truncation_level,
            encoded_truncation_level=self.encoded_truncation_level,
            use_unique_codes=False,
        )
        self._model = cfg.make()
        stft_layer = sl.STFT.Config(
            frame_length=cfg.stft_frame_length,
            frame_step=cfg.stft_frame_step,
            fft_length=cfg.stft_fft_length,
            window_fn=sl_signal.hann_window,
            time_padding="reverse_causal",
            fft_padding="right",
        ).make()

        enc_flat = safetensors_flax.load_file(str(self.encoder_weights_path))
        enc_params = self._extract_subtree(
            enc_flat,
            ("params/encoder/", "params/soundstream/encoder/", "encoder/"),
        )

        # Quantizer may live inside encoder.safetensors or in quantizer/mrt3_base checkpoint
        quant_params = None
        for prefix in (
            "params/quantizer/",
            "params/soundstream/quantizer/",
            "quantizer/",
        ):
            if any(k.startswith(prefix) for k in enc_flat):
                quant_params = self._extract_subtree(enc_flat, (prefix,))
                break
        if quant_params is None:
            q_path = self._resolve_quantizer_path()
            q_flat = safetensors_flax.load_file(str(q_path))
            quant_params = self._extract_subtree(
                q_flat,
                (
                    "params/soundstream/quantizer/",
                    "params/quantizer/",
                    "soundstream/quantizer/",
                    "quantizer/",
                ),
            )

        self._params = {"params": {"encoder": enc_params, "quantizer": quant_params}}

        model = self._model
        compute_dtype = cfg.compute_dtype

        def _encode_from_spec(mod, spec_seq):
            emb = mod.encoder.layer(spec_seq, training=False)
            return mod.quantizer.embeddings_to_codes(emb)

        @jax.jit
        def _encode_fn(params, waveform_b_t_c):
            # Bypass upstream jax/spectrostream.py spectrostream_stft_config missing
            # `validate_input_spec=False` for 2-channel stereo inputs (fixed in MLX port).
            seq = sl.Sequence(
                waveform_b_t_c,
                jnp.ones((waveform_b_t_c.shape[0], waveform_b_t_c.shape[1]), dtype=jnp.bool_),
            )
            stft_seq = stft_layer.apply({}, seq, training=False, method=stft_layer.layer)
            spec_seq = stft_seq.apply_values(
                lambda v: v.view(jnp.float32)[:, :, :-1].astype(compute_dtype)
            )
            codes_seq = model.apply(params, spec_seq, method=_encode_from_spec)
            return codes_seq.values

        self._jit_encode = _encode_fn

    def encode(
        self,
        audio_48k_stereo: np.ndarray,
        *,
        num_rvq: int = TARGET_RVQ_LEVELS,
    ) -> np.ndarray:
        assert 1 <= num_rvq <= self.encoded_truncation_level, (
            f"Requested num_rvq={num_rvq} exceeds encoded_truncation_level="
            f"{self.encoded_truncation_level}"
        )
        audio = _validate_48k_stereo(audio_48k_stereo)
        num_frames = audio.shape[0] // FRAME_SAMPLES
        trimmed = np.ascontiguousarray(audio[: num_frames * FRAME_SAMPLES], dtype=np.float32)

        self._ensure_loaded()
        import jax
        import jax.numpy as jnp

        # Run full sequence in one causal layer pass (zero chunk-boundary artifacts).
        # Right-pad slices >= 250 frames (10 s) to multiples of `chunk_frames` (1000 = 40 s)
        # so XLA compiles only ~5-6 static shapes across a multi-show dataset instead of
        # recompiling per slice length. Bit-exact since encoder_lookahead=0 & causal=True.
        bucket = self.chunk_frames
        if bucket > 0 and num_frames >= 250:
            padded_frames = ((num_frames + bucket - 1) // bucket) * bucket
        else:
            padded_frames = num_frames

        if padded_frames > num_frames:
            padded = np.zeros((padded_frames * FRAME_SAMPLES, TARGET_CHANNELS), dtype=np.float32)
            padded[: trimmed.shape[0]] = trimmed
            waveform_b_t_c = jnp.asarray(padded[None, :, :], dtype=jnp.float32)
        else:
            waveform_b_t_c = jnp.asarray(trimmed[None, :, :], dtype=jnp.float32)

        codes_full = np.asarray(jax.device_get(self._jit_encode(self._params, waveform_b_t_c)))[0]
        codes = codes_full[:num_frames]
        assert codes.ndim == 2 and codes.shape[0] == num_frames, (
            f"Expected ({num_frames}, Q) codes from JAX encoder, got {codes.shape}"
        )
        out = np.asarray(codes[:, :num_rvq], dtype=np.int32)
        assert int(out.min()) >= 0 and int(out.max()) < CODEBOOK_SIZE, (
            f"JAX SpectroStream tokens out of [0, {CODEBOOK_SIZE - 1}]: "
            f"min={out.min()}, max={out.max()}"
        )
        return np.ascontiguousarray(out, dtype=np.uint16)


class MusicCoCaStyleEncoder:
    """Frozen MusicCoCa TFLite encoder using soxr VHQ 48 kHz -> 16 kHz resampling."""

    def __init__(
        self,
        resource_dir: Path | None = None,
        *,
        magenta_home: Path | None = None,
        workers: int = 1,
    ) -> None:
        if resource_dir is None:
            home = _resolve_magenta_home(magenta_home)
            resource_dir = home / "resources" / "musiccoca"
        self.resource_dir = Path(resource_dir)
        self.workers = max(1, int(workers))
        self._model = None
        self._tls = threading.local()
        self._pool: ThreadPoolExecutor | None = None

    def _make_model(self):
        if not self.resource_dir.exists():
            raise FileNotFoundError(
                f"MusicCoCa resource directory not found at {self.resource_dir}. "
                "Run `mrt models init --a2a` or pass --magenta-home explicitly."
            )
        from magenta_rt.musiccoca import MusicCoCa

        return MusicCoCa(resource_dir=self.resource_dir, lazy=True)

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        self._model = self._make_model()

    def _get_thread_model(self):
        model = getattr(self._tls, "model", None)
        if model is None:
            model = self._make_model()
            self._tls.model = model
        return model

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def encode_audio_windows(
        self,
        audio_48k_stereo: np.ndarray,
        *,
        clip_sec: float = 10.0,
        hop_sec: float = 5.0,
    ) -> np.ndarray:
        """Encode 48 kHz stereo accompaniment into sliding `(W, 12)` uint16 style tokens."""
        assert clip_sec > 0 and hop_sec > 0
        audio = _validate_48k_stereo(audio_48k_stereo)
        # Convert stereo to mono average and resample 48 kHz -> 16 kHz via soxr VHQ (never librosa)
        mono_48k = np.mean(audio.astype(np.float64), axis=1).astype(np.float32)
        mono_16k = soxr.resample(
            mono_48k, TARGET_SAMPLE_RATE, MUSICCOCA_SAMPLE_RATE, quality="VHQ"
        ).astype(np.float32, copy=False)
        assert mono_16k.ndim == 1 and mono_16k.shape[0] > 0
        assert np.isfinite(mono_16k).all()

        from magenta_rt.audio import Waveform

        clip_samples = round(clip_sec * MUSICCOCA_SAMPLE_RATE)
        hop_samples = round(hop_sec * MUSICCOCA_SAMPLE_RATE)
        assert clip_samples > 0 and hop_samples > 0

        if self.workers > 1 and mono_16k.shape[0] > hop_samples:
            clips: list[np.ndarray] = []
            for start in range(0, mono_16k.shape[0], hop_samples):
                seg = mono_16k[start : start + clip_samples]
                if seg.shape[0] < clip_samples:
                    seg = np.pad(seg, (0, clip_samples - seg.shape[0]), mode="constant")
                clips.append(seg)

            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=self.workers)

            def _encode_one_clip(clip_16k: np.ndarray) -> np.ndarray:
                model = self._get_thread_model()
                wf_clip = Waveform(clip_16k[:, None], sample_rate=MUSICCOCA_SAMPLE_RATE)
                emb = model.embed_batch_audio(
                    [wf_clip],
                    hop_length=clip_sec,
                    pool_across_time=False,
                    pad_end=True,
                )
                assert emb.shape[0] == 1 and emb.shape[1] == 1, emb.shape
                return np.asarray(model.tokenize(emb[0])[0], dtype=np.int32)

            tokens = np.stack(list(self._pool.map(_encode_one_clip, clips)), axis=0)
        else:
            self._ensure_loaded()
            # Already 16 kHz mono so MusicCoCa's internal as_mono()/resample() are exact no-ops
            wf = Waveform(mono_16k[:, None], sample_rate=MUSICCOCA_SAMPLE_RATE)
            embeddings = self._model.embed_batch_audio(
                [wf],
                hop_length=hop_sec,
                pool_across_time=False,
                pad_end=True,
            )
            assert embeddings.ndim == 3 and embeddings.shape[0] == 1, embeddings.shape
            tokens = self._model.tokenize(embeddings[0])

        assert tokens.ndim == 2 and tokens.shape[1] == STYLE_RVQ_LEVELS, (
            f"Expected (W, {STYLE_RVQ_LEVELS}) style tokens, got {tokens.shape}"
        )
        out = np.asarray(tokens, dtype=np.int32)
        assert int(out.min()) >= 0 and int(out.max()) < CODEBOOK_SIZE, (
            f"MusicCoCa tokens out of [0, {CODEBOOK_SIZE - 1}]: min={out.min()}, max={out.max()}"
        )
        return np.ascontiguousarray(out, dtype=np.uint16)

    def encode_text(
        self,
        text: str,
        *,
        use_mapper: bool = True,
        seed: int = 0,
    ) -> np.ndarray:
        """Encode a text prompt into `(12,)` uint16 MusicCoCa style tokens."""
        self._ensure_loaded()
        emb = self._model.embed(text, use_mapper=use_mapper, seed=seed)
        tokens = np.asarray(self._model.tokenize(emb), dtype=np.int32)
        assert tokens.shape == (STYLE_RVQ_LEVELS,), tokens.shape
        assert int(tokens.min()) >= 0 and int(tokens.max()) < CODEBOOK_SIZE
        return np.ascontiguousarray(tokens, dtype=np.uint16)


def create_spectrostream_encoder(
    backend: str = "auto",
    *,
    magenta_home: Path | None = None,
    encoder_weights_path: Path | None = None,
    quantizer_weights_path: Path | None = None,
) -> SpectroStreamEncoderProtocol:
    """Factory returning the requested MLX or JAX frozen SpectroStream encoder."""
    resolved = resolve_codec_backend(backend)
    if resolved == "mlx":
        return MLXSpectroStreamEncoder(
            encoder_path=encoder_weights_path,
            magenta_home=magenta_home,
        )
    return JAXSpectroStreamEncoder(
        encoder_weights_path=encoder_weights_path,
        quantizer_weights_path=quantizer_weights_path,
        magenta_home=magenta_home,
    )
