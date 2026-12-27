"""Milestone 2 unit tests for 8-frame alignment, MRT3 encoder packing, and offline sharding."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from magenta_rt.jax import model as mrt_model
from magenta_rt.jax import system as mrt_system

from mrt3_goose.audio import TARGET_SAMPLE_RATE, write_pcm_48k
from mrt3_goose.config import DEFAULT_TOKENIZE_CONFIG_PATH, TokenizeConfig, load_tokenize_config
from mrt3_goose.tokenize.alignment import (
    CFG_AUDIO_CODEBOOK_SIZE,
    CFG_AUDIO_MIN,
    CFG_AUDIO_STEP,
    CFG_MUSICCOCA_CODEBOOK_SIZE,
    CFG_MUSICCOCA_MIN,
    CFG_MUSICCOCA_STEP,
    CFG_ROLE_CODEBOOK_SIZE,
    CFG_ROLE_MIN,
    CFG_ROLE_STEP,
    CODEBOOK_SIZE,
    DROPOUT_TOKEN_ID,
    ENCODER_NUM_CHANNELS,
    FRAME_SAMPLES,
    INPUT_RVQ_LEVELS,
    LOOKAHEAD_FRAMES,
    ROLE_NAMES,
    ROLE_SHARD_KEYS,
    STYLE_RVQ_LEVELS,
    TARGET_RVQ_LEVELS,
    align_input_and_target,
    decode_target_unique_tokens,
    discretize_cfg_token,
    encode_target_unique_tokens,
    expand_style_windows_to_frames,
    pack_encoder_inputs,
    sample_training_guidance,
)
from mrt3_goose.tokenize.sharder import (
    load_token_shard,
    mix_role_stems,
    shard_slices,
)


def test_load_tokenize_config_default_yaml() -> None:
    cfg = load_tokenize_config(DEFAULT_TOKENIZE_CONFIG_PATH)
    assert cfg.sample_rate == TARGET_SAMPLE_RATE
    assert cfg.frame_rate_hz == 25
    assert cfg.frame_samples == FRAME_SAMPLES == 1920
    assert cfg.lookahead_frames == LOOKAHEAD_FRAMES == 8
    assert cfg.roles == ROLE_NAMES
    assert cfg.input_rvq_levels == 8
    assert cfg.target_rvq_levels == 12
    assert cfg.style_rvq_levels == 12


def test_8frame_lookahead_alignment_math_and_edge_trim() -> None:
    length = 100
    t_idx = np.arange(length, dtype=np.int32)[:, None]
    guitar = (t_idx * 3 + np.arange(INPUT_RVQ_LEVELS, dtype=np.int32)[None, :]) % CODEBOOK_SIZE
    target = (t_idx * 7 + np.arange(TARGET_RVQ_LEVELS, dtype=np.int32)[None, :]) % CODEBOOK_SIZE

    g_al, t_al = align_input_and_target(guitar, target, lookahead_frames=8, trim_edge_frames=0)
    assert g_al.shape == (92, 8)
    assert t_al.shape == (92, 12)
    # Encoder at step t observes guitar[t]; decoder target at step t is accomp[t + 8]
    np.testing.assert_array_equal(g_al, guitar[:92])
    np.testing.assert_array_equal(t_al, target[8:])

    # With edge trimming: T = 100 - 2*5 - 8 = 82
    g_trim, t_trim = align_input_and_target(guitar, target, lookahead_frames=8, trim_edge_frames=5)
    assert g_trim.shape == (82, 8)
    assert t_trim.shape == (82, 12)
    np.testing.assert_array_equal(g_trim, guitar[5:87])
    np.testing.assert_array_equal(t_trim, target[13:95])

    # Frame-count mismatch must fail loudly
    with pytest.raises(AssertionError, match="Frame-count parity"):
        align_input_and_target(guitar[:-1], target)

    # Out-of-bounds token must fail loudly
    bad_guitar = guitar.copy()
    bad_guitar[10, 0] = 1024
    with pytest.raises(AssertionError, match="out of bounds"):
        align_input_and_target(bad_guitar, target)

    # Sequence too short for lookahead must fail loudly
    with pytest.raises(ValueError, match="too short"):
        align_input_and_target(guitar[:8], target[:8], lookahead_frames=8)


def test_unique_target_encoding_roundtrip_and_upstream_parity() -> None:
    rng = np.random.default_rng(123)
    raw = rng.integers(0, CODEBOOK_SIZE, size=(2, 50, TARGET_RVQ_LEVELS), dtype=np.int32)
    unique = encode_target_unique_tokens(raw)

    assert unique.shape == raw.shape
    assert int(unique.min()) >= 6
    assert int(unique.max()) <= 12293
    for q in range(TARGET_RVQ_LEVELS):
        assert int(unique[..., q].min()) >= 6 + q * CODEBOOK_SIZE
        assert int(unique[..., q].max()) < 6 + (q + 1) * CODEBOOK_SIZE

    # Exact inverse matches both our decoder and upstream convert_from_unique_codes
    decoded = decode_target_unique_tokens(unique)
    np.testing.assert_array_equal(decoded, raw)
    upstream_decoded = np.asarray(mrt_system.convert_from_unique_codes(unique, CODEBOOK_SIZE))
    np.testing.assert_array_equal(upstream_decoded, raw)

    # Cross-codebook corruption must fail loudly
    corrupted = unique.copy()
    corrupted[0, 0, 0] = unique[0, 0, 1]
    with pytest.raises(AssertionError, match="out-of-codebook"):
        decode_target_unique_tokens(corrupted)


def test_cfg_discretization_and_encoder_packing_match_upstream_a2a() -> None:
    # 1. Exact agreement with upstream discretize_cfg across full ranges + out-of-range clamps
    for step, cb_size, cfg_min in [
        (CFG_MUSICCOCA_STEP, CFG_MUSICCOCA_CODEBOOK_SIZE, CFG_MUSICCOCA_MIN),
        (CFG_AUDIO_STEP, CFG_AUDIO_CODEBOOK_SIZE, CFG_AUDIO_MIN),
        (CFG_ROLE_STEP, CFG_ROLE_CODEBOOK_SIZE, CFG_ROLE_MIN),
    ]:
        for val in np.linspace(-2.5, 5.5, 81):
            ours = discretize_cfg_token(float(val), step, cb_size, cfg_min)
            upstream = mrt_system.discretize_cfg(float(val), step, cb_size - 1, cfg_min)
            assert ours == upstream, f"Mismatch at val={val}: {ours} != {upstream}"

    # 2. Verify exact +7 vs +6 encoder channel offsets against MagentaRTA2A.input_configs
    a2a = mrt_model.MagentaRTA2A()
    assert a2a.input_num_channels == ENCODER_NUM_CHANNELS == 24
    expected_offsets = []
    for cfg in a2a.input_configs:
        expected_offsets.extend([cfg.token_offset] * cfg.rvq_truncation_level)
    assert expected_offsets[:21] == [7] * 21
    assert expected_offsets[21:] == [6] * 3

    num_frames = 10
    style = np.zeros((num_frames, STYLE_RVQ_LEVELS), dtype=np.int32)
    guitar = np.full((num_frames, INPUT_RVQ_LEVELS), 1023, dtype=np.int32)
    packed = pack_encoder_inputs(
        style_tokens=style,
        guitar_tokens=guitar,
        role_id="bass+drums+other",
        cfg_musiccoca=-1.0,  # raw bin 0 -> +6 = 6
        cfg_audio=2.0,  # raw bin 20 -> +6 = 26
        cfg_role=4.0,  # raw bin 25 -> +6 = 31
    )
    assert packed.shape == (num_frames, 24)
    assert packed.dtype == np.int32
    assert np.all(packed[:, 0:12] == 7)
    assert np.all(packed[:, 12:20] == 1030)
    assert np.all(packed[:, 20:21] == 13)  # role_id=6 + 7 = 13
    assert np.all(packed[:, 21:22] == 6)
    assert np.all(packed[:, 22:23] == 26)
    assert np.all(packed[:, 23:24] == 31)

    # Verify masking puts row 6 (DROPOUT_TOKEN_ID) into +7 channels while leaving CFG intact
    masked = pack_encoder_inputs(
        style_tokens=style,
        guitar_tokens=guitar,
        role_id="bass",
        cfg_musiccoca=1.4,
        cfg_audio=0.6,
        cfg_role=3.6,
        mask_style=True,
        mask_guitar=True,
        mask_role=True,
    )
    assert np.all(masked[:, 0:21] == DROPOUT_TOKEN_ID)
    assert np.all(masked[:, 21:22] == 6 + discretize_cfg_token(1.4, 0.2, 26, -1.0))
    assert np.all(masked[:, 22:23] == 6 + discretize_cfg_token(0.6, 0.1, 21, 0.0))
    assert np.all(masked[:, 23:24] == 6 + discretize_cfg_token(3.6, 0.2, 26, -1.0))


def test_expand_style_windows_and_sample_training_guidance() -> None:
    windows = np.arange(36, dtype=np.int32).reshape(3, 12)
    expanded = expand_style_windows_to_frames(windows, num_frames=300, style_hop_frames=125)
    assert expanded.shape == (300, 12)
    np.testing.assert_array_equal(expanded[0], windows[0])
    np.testing.assert_array_equal(expanded[124], windows[0])
    np.testing.assert_array_equal(expanded[125], windows[1])
    np.testing.assert_array_equal(expanded[250], windows[2])
    np.testing.assert_array_equal(expanded[299], windows[2])

    rng = np.random.default_rng(7)
    samples = [sample_training_guidance(rng) for _ in range(400)]
    mc_vals = [s.cfg_musiccoca for s in samples]
    aud_vals = [s.cfg_audio for s in samples]
    role_vals = [s.cfg_role for s in samples]
    assert min(mc_vals) == pytest.approx(-1.0) and max(mc_vals) == pytest.approx(4.0)
    assert min(aud_vals) == pytest.approx(0.0) and max(aud_vals) == pytest.approx(2.0)
    assert min(role_vals) == pytest.approx(-1.0) and max(role_vals) == pytest.approx(4.0)
    assert any(s.mask_style for s in samples) and any(not s.mask_style for s in samples)
    assert any(s.mask_role for s in samples) and any(not s.mask_role for s in samples)


class _MockSpectroStreamEncoder:
    """Fast deterministic mock SpectroStream encoder verifying waveform shapes & linear sums."""

    backend_name = "mock"

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, ...], int, float]] = []

    def encode(self, audio_48k_stereo: np.ndarray, *, num_rvq: int = 12) -> np.ndarray:
        assert audio_48k_stereo.ndim == 2 and audio_48k_stereo.shape[1] == 2
        num_frames = audio_48k_stereo.shape[0] // FRAME_SAMPLES
        mean_abs = float(np.mean(np.abs(audio_48k_stereo)))
        self.calls.append((audio_48k_stereo.shape, num_rvq, mean_abs))
        # Deterministic frame-energy-dependent codes in [0, 1023]
        base = int(round(mean_abs * 1000.0)) % CODEBOOK_SIZE
        frames = np.arange(num_frames, dtype=np.int32)[:, None]
        qs = np.arange(num_rvq, dtype=np.int32)[None, :]
        return ((base + frames * 5 + qs * 13) % CODEBOOK_SIZE).astype(np.uint16)


class _MockStyleEncoder:
    """Fast deterministic mock MusicCoCa encoder."""

    def __init__(self) -> None:
        self.calls = 0

    def encode_audio_windows(
        self,
        audio_48k_stereo: np.ndarray,
        *,
        clip_sec: float = 10.0,
        hop_sec: float = 5.0,
    ) -> np.ndarray:
        self.calls += 1
        dur = audio_48k_stereo.shape[0] / float(TARGET_SAMPLE_RATE)
        num_wins = max(1, int(np.ceil(dur / hop_sec)))
        w = np.arange(num_wins, dtype=np.int32)[:, None]
        q = np.arange(STYLE_RVQ_LEVELS, dtype=np.int32)[None, :]
        return ((w * 17 + q * 11) % CODEBOOK_SIZE).astype(np.uint16)

    def encode_text(self, text: str, *, use_mapper: bool = True, seed: int = 0) -> np.ndarray:
        del text, use_mapper, seed
        return np.arange(STYLE_RVQ_LEVELS, dtype=np.uint16)


def _write_synthetic_slice(
    slice_dir: Path, duration_sec: float, seed: int
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * TARGET_SAMPLE_RATE))
    stems = {
        "bass": (0.10 * rng.standard_normal((n_samples, 2))).astype(np.float32),
        "drums": (0.15 * rng.standard_normal((n_samples, 2))).astype(np.float32),
        "guitar": (0.12 * rng.standard_normal((n_samples, 2))).astype(np.float32),
        "other": (0.08 * rng.standard_normal((n_samples, 2))).astype(np.float32),
    }
    for name, arr in stems.items():
        write_pcm_48k(slice_dir / f"{name}.wav", arr, subtype="PCM_24")
    return stems


def test_sharder_dry_run_all_7_roles_resumable_skip_and_qa_filtering(tmp_path: Path) -> None:
    slices_root = tmp_path / "slices"
    stems_green = _write_synthetic_slice(slices_root / "trackA__s001", 12.0, seed=1)
    _write_synthetic_slice(slices_root / "trackA__s002", 12.0, seed=2)
    _write_synthetic_slice(slices_root / "trackA__s003", 12.0, seed=3)

    # Verify exact linear role summing math
    full_mix = mix_role_stems(stems_green, "bass+drums+other")
    expected_full = (
        stems_green["bass"].astype(np.float64)
        + stems_green["drums"].astype(np.float64)
        + stems_green["other"].astype(np.float64)
    ).astype(np.float32)
    np.testing.assert_allclose(full_mix, expected_full, atol=1e-6)

    # QA manifest: s001=green, s002=yellow, s003=red
    qa_manifest = tmp_path / "qa_manifest.json"
    qa_manifest.write_text(
        json.dumps(
            {
                "slices": [
                    {
                        "slice_id": "trackA__s001",
                        "track_id": "trackA",
                        "bucket": "green",
                        "energy_state": "groove",
                    },
                    {
                        "slice_id": "trackA__s002",
                        "track_id": "trackA",
                        "bucket": "yellow",
                        "energy_state": "peak",
                    },
                    {
                        "slice_id": "trackA__s003",
                        "track_id": "trackA",
                        "bucket": "red",
                        "energy_state": "build",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    # Audit override: keep yellow s002, drop red s003
    audit_decisions = tmp_path / "audit_decisions.json"
    audit_decisions.write_text(
        json.dumps(
            {
                "decisions": [
                    {"slice_id": "trackA__s002", "decision": "keep"},
                    {"slice_id": "trackA__s003", "decision": "drop"},
                ]
            }
        ),
        encoding="utf-8",
    )

    cfg = TokenizeConfig()
    out_dir = tmp_path / "shards"

    # 1. Dry run: selects s001 + s002, writes zero shards
    dry_records, dry_manifest = shard_slices(
        [slices_root],
        out_dir,
        cfg,
        spectrostream_encoder=None,
        style_encoder=None,
        qa_manifest_path=qa_manifest,
        audit_decisions_path=audit_decisions,
        dry_run=True,
    )
    assert dry_manifest is None
    assert [r.slice_id for r in dry_records] == ["trackA__s001", "trackA__s002"]
    assert all(r.status == "dry_run" for r in dry_records)
    assert all(r.num_frames == 300 and r.aligned_frames == 292 for r in dry_records)
    assert not out_dir.exists()

    # 2. Full sharding run with mock codecs
    ss_mock = _MockSpectroStreamEncoder()
    style_mock = _MockStyleEncoder()
    records, manifest_path = shard_slices(
        [slices_root],
        out_dir,
        cfg,
        spectrostream_encoder=ss_mock,
        style_encoder=style_mock,
        qa_manifest_path=qa_manifest,
        audit_decisions_path=audit_decisions,
        dry_run=False,
    )
    assert manifest_path is not None and manifest_path.exists()
    assert [r.status for r in records] == ["tokenized", "tokenized"]
    # 2 slices * (1 guitar + 7 roles) = 16 SpectroStream calls; 2 MusicCoCa calls
    assert len(ss_mock.calls) == 16
    assert style_mock.calls == 2

    # Inspect written shard contents via load_token_shard
    shard = load_token_shard(out_dir / "trackA__s001.npz")
    assert shard.slice_id == "trackA__s001"
    assert shard.guitar_tokens.shape == (300, 8)
    assert set(shard.role_tokens.keys()) == set(ROLE_NAMES)
    assert all(arr.shape == (300, 12) for arr in shard.role_tokens.values())
    assert shard.style_tokens.shape == (3, 12)  # ceil(12s / 5s) = 3
    assert shard.style_hop_frames == 125
    assert shard.lookahead_frames == 8
    assert shard.metadata["energy_state"] == "groove"
    assert shard.metadata["aligned_frames"] == 292

    # Also verify on-disk storage uses compact uint16
    with np.load(out_dir / "trackA__s001.npz", allow_pickle=False) as raw_npz:
        assert raw_npz["guitar_tokens"].dtype == np.uint16
        assert raw_npz["style_tokens"].dtype == np.uint16
        for role_key in ROLE_SHARD_KEYS.values():
            assert raw_npz[role_key].dtype == np.uint16

    # 3. Resumable re-run skips all valid shards with ZERO codec calls
    ss_mock2 = _MockSpectroStreamEncoder()
    style_mock2 = _MockStyleEncoder()
    resumed_records, _ = shard_slices(
        [slices_root],
        out_dir,
        cfg,
        spectrostream_encoder=ss_mock2,
        style_encoder=style_mock2,
        qa_manifest_path=qa_manifest,
        audit_decisions_path=audit_decisions,
        dry_run=False,
    )
    assert [r.status for r in resumed_records] == ["skipped", "skipped"]
    assert len(ss_mock2.calls) == 0
    assert style_mock2.calls == 0


def test_jax_spectrostream_encoder_stereo_smoke(tmp_path: Path) -> None:
    """Verify JAXSpectroStreamEncoder loads separate encoder+quantizer safetensors & encodes 48k."""
    import flax.linen as nn
    import flax.traverse_util as flaxtu
    import jax
    import jax.numpy as jnp
    import safetensors.flax as safetensors_flax
    import sequence_layers.jax as sl
    from magenta_rt.jax import spectrostream as jax_ss
    from sequence_layers.jax import signal as sl_signal

    from mrt3_goose.tokenize.codecs import JAXSpectroStreamEncoder

    cfg = jax_ss.stft_spectrostream_40ms_generic_48khz_stereo_config(
        rvq_truncation_level=12, encoded_truncation_level=12, use_unique_codes=False
    )
    ss = cfg.make()
    stft_layer = sl.STFT.Config(
        frame_length=cfg.stft_frame_length,
        frame_step=cfg.stft_frame_step,
        fft_length=cfg.stft_fft_length,
        window_fn=sl_signal.hann_window,
        time_padding="reverse_causal",
        fft_padding="right",
    ).make()

    dummy = sl.Sequence(
        jnp.zeros((1, FRAME_SAMPLES * 2, 2), dtype=jnp.float32),
        jnp.ones((1, FRAME_SAMPLES * 2), dtype=jnp.bool_),
    )
    spec = stft_layer.apply({}, dummy, training=False, method=stft_layer.layer).apply_values(
        lambda v: v.view(jnp.float32)[:, :, :-1]
    )

    def _init_enc_q(mod, spec_seq):
        return mod.quantizer.embeddings_to_codes(mod.encoder.layer(spec_seq, training=False))

    variables = nn.unbox(ss.init(jax.random.PRNGKey(0), spec, method=_init_enc_q))
    enc_flat = {
        "params/encoder/" + "/".join(k): v
        for k, v in flaxtu.flatten_dict(variables["params"]["encoder"]).items()
    }
    q_flat = {
        "params/soundstream/quantizer/" + "/".join(k): v
        for k, v in flaxtu.flatten_dict(variables["params"]["quantizer"]).items()
    }
    enc_path = tmp_path / "encoder.safetensors"
    q_path = tmp_path / "mrt3_base.safetensors"
    safetensors_flax.save_file(enc_flat, str(enc_path))
    safetensors_flax.save_file(q_flat, str(q_path))

    encoder = JAXSpectroStreamEncoder(
        encoder_weights_path=enc_path,
        quantizer_weights_path=q_path,
    )
    rng = np.random.default_rng(5)
    audio = (0.1 * rng.standard_normal((FRAME_SAMPLES * 3 + 77, 2))).astype(np.float32)
    codes_12 = encoder.encode(audio, num_rvq=12)
    codes_8 = encoder.encode(audio, num_rvq=8)
    assert codes_12.shape == (3, 12) and codes_12.dtype == np.uint16
    assert codes_8.shape == (3, 8) and codes_8.dtype == np.uint16
    np.testing.assert_array_equal(codes_8, codes_12[:, :8])
    assert int(codes_12.max()) < CODEBOOK_SIZE


def test_musiccoca_style_encoder_parallel_matches_serial(tmp_path: Path) -> None:
    """Multi-worker MusicCoCaStyleEncoder must match single-threaded output bit-for-bit."""
    import hashlib

    from magenta_rt.musiccoca import MusicCoCaBase, MusicCoCaConfiguration

    from mrt3_goose.tokenize.codecs import MusicCoCaStyleEncoder

    class _ThreadSafeMockMusicCoCa(MusicCoCaBase):
        def __init__(self) -> None:
            super().__init__(MusicCoCaConfiguration())

        def _embed_batch_text(self, batch_text, use_mapper=False, seed=0):
            raise NotImplementedError

        def _embed_batch_clips(self, batch_clips: np.ndarray) -> np.ndarray:
            out = []
            for clip in batch_clips:
                seed = int(hashlib.sha256(clip.tobytes()).hexdigest(), 16) % (2**32)
                out.append(
                    np.random.default_rng(seed).standard_normal(self.config.embedding_dim)
                )
            return np.asarray(out, dtype=np.float32)

        def tokenize(self, embeddings: np.ndarray) -> np.ndarray:
            flat = embeddings.reshape((-1, self.config.embedding_dim))
            toks = []
            for emb in flat:
                norm = float(np.linalg.norm(emb))
                normed = (emb / norm).astype(np.float32) if norm > 0 else emb.astype(np.float32)
                seed = int(hashlib.sha256(normed.tobytes()).hexdigest(), 16) % (2**32)
                toks.append(
                    np.random.default_rng(seed).integers(
                        0, self.config.rvq_codebook_size, size=(self.config.rvq_depth,)
                    )
                )
            return np.asarray(toks, dtype=np.int32).reshape(
                embeddings.shape[:-1] + (self.config.rvq_depth,)
            )

    rng = np.random.default_rng(123)
    # 22 seconds @ 48 kHz stereo -> 5 sliding 10s windows (hop=5s), last clip padded
    audio = (0.1 * rng.standard_normal((48_000 * 22, 2))).astype(np.float32)

    enc_serial = MusicCoCaStyleEncoder(resource_dir=tmp_path, workers=1)
    enc_parallel = MusicCoCaStyleEncoder(resource_dir=tmp_path, workers=4)
    enc_serial._make_model = _ThreadSafeMockMusicCoCa  # type: ignore[method-assign]
    enc_parallel._make_model = _ThreadSafeMockMusicCoCa  # type: ignore[method-assign]
    try:
        tok_serial = enc_serial.encode_audio_windows(audio, clip_sec=10.0, hop_sec=5.0)
        tok_parallel = enc_parallel.encode_audio_windows(audio, clip_sec=10.0, hop_sec=5.0)
    finally:
        enc_serial.close()
        enc_parallel.close()

    assert tok_serial.shape == (5, 12) and tok_serial.dtype == np.uint16
    np.testing.assert_array_equal(tok_serial, tok_parallel)


def test_mix_role_stems_other_gain_db_and_shard_metadata(tmp_path: Path) -> None:
    """other_gain_db + uniform mix_attenuation_db fail loudly on clip & guard shard reuse."""
    slice_dir = tmp_path / "slices" / "track_x__s001"
    stems = _write_synthetic_slice(slice_dir, duration_sec=2.0, seed=19)

    # Uniform attenuation applies identically to all roles (bass+drums matches bass+drums+other)
    att_db = 3.0
    att_scale = 10.0 ** (-att_db / 20.0)
    boosted = mix_role_stems(
        stems, "bass+drums+other", other_gain_db=6.0, mix_attenuation_db=att_db
    )
    expected = (
        stems["bass"] + stems["drums"] + stems["other"] * (10.0 ** (6.0 / 20.0))
    ) * att_scale
    np.testing.assert_allclose(boosted, expected.astype(np.float32), atol=1e-5)

    bd_att = mix_role_stems(stems, "bass+drums", other_gain_db=6.0, mix_attenuation_db=att_db)
    np.testing.assert_allclose(
        bd_att, ((stems["bass"] + stems["drums"]) * att_scale).astype(np.float32), atol=1e-6
    )

    # Clipping without sufficient uniform attenuation must fail loudly instead of per-role scaling
    hot_stems = {k: (v * 3.0).astype(np.float32) for k, v in stems.items()}
    with pytest.raises(ValueError, match="clipped"):
        mix_role_stems(hot_stems, "bass+drums+other", other_gain_db=6.0)

    cfg = TokenizeConfig(demix_profile="standard", other_gain_db=4.0, mix_attenuation_db=3.0)
    ss_enc = _MockSpectroStreamEncoder()
    st_enc = _MockStyleEncoder()
    out_dir = tmp_path / "shards"
    records, _ = shard_slices(
        slice_inputs=[slice_dir],
        out_dir=out_dir,
        cfg=cfg,
        spectrostream_encoder=ss_enc,
        style_encoder=st_enc,
    )
    assert len(records) == 1
    sh = load_token_shard(Path(records[0].shard_path))
    assert sh.metadata["demix_profile"] == "standard"
    assert sh.metadata["other_gain_db"] == pytest.approx(4.0)
    assert sh.metadata["mix_attenuation_db"] == pytest.approx(3.0)

    # Re-tokenizing into same out_dir with different gain without --overwrite fails loudly
    cfg_diff = TokenizeConfig(demix_profile="standard", other_gain_db=0.0, mix_attenuation_db=0.0)
    with pytest.raises(ValueError, match="incompatible mix settings"):
        shard_slices(
            slice_inputs=[slice_dir],
            out_dir=out_dir,
            cfg=cfg_diff,
            spectrostream_encoder=ss_enc,
            style_encoder=st_enc,
            overwrite=False,
        )
