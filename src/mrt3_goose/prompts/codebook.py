"""CPU-only MusicCoCa RVQ codebook extraction, verification, and token decoding.

Reads the single `mulan_dequantizer/embedding` tensor from `mrt3_base.safetensors`
on CPU, verifies a pure-NumPy residual vector quantizer matches
`LiveMusicCoCaEncoder.tokenize` across real embeddings, and caches the
`(12, 1024, 768)` float32 codebook as `.npy` for Tier-2 live token decoding.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mrt3_goose.export.a2a_presets import (
    MUSICCOCA_CLIP_SEC,
    MUSICCOCA_VOCAB_SIZE,
    NUM_MUSICCOCA_TOKENS,
    LiveMusicCoCaEncoder,
    StyleEncoder,
    l2_normalize,
    validate_tokens,
)

CODEBOOK_TENSOR_KEY = (
    "params/depthformer/encoder/body/layers_1/"
    "branched_mulan_embedder/mulan_embedder/mulan_dequantizer/embedding"
)
CODEBOOK_FILENAME = "musiccoca_rvq_codebook.npy"
CODEBOOK_LEVELS = NUM_MUSICCOCA_TOKENS  # 12
CODEBOOK_RAW_VOCAB = 1031
CODEBOOK_RESERVED_OFFSET = 7
CODEBOOK_VOCAB = MUSICCOCA_VOCAB_SIZE  # 1024
CODEBOOK_DIM = 768


def _load_yaml_paths(config_path: Path | None) -> dict[str, Any]:
    if config_path is None:
        return {}
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def resolve_checkpoint_path(
    checkpoint: Path | str | None = None,
    *,
    config_path: Path | None = None,
    magenta_home: Path | str | None = None,
) -> Path:
    """Resolve `mrt3_base.safetensors` path from CLI flag, YAML config, env, or `magenta_rt.paths`."""
    if checkpoint is not None and str(checkpoint).strip():
        return Path(checkpoint).expanduser()
    cfg = _load_yaml_paths(config_path)
    for key in ("checkpoint", "checkpoint_path", "base_checkpoint"):
        val = cfg.get(key)
        if isinstance(val, str) and val.strip():
            return Path(val).expanduser()
    env_ckpt = os.environ.get("MRT3_CHECKPOINT", "").strip()
    if env_ckpt:
        return Path(env_ckpt).expanduser()
    if magenta_home is not None and str(magenta_home).strip():
        return Path(magenta_home).expanduser() / "checkpoints" / "mrt3_base.safetensors"
    cfg_home = cfg.get("magenta_home")
    if isinstance(cfg_home, str) and cfg_home.strip():
        return Path(cfg_home).expanduser() / "checkpoints" / "mrt3_base.safetensors"
    from magenta_rt import paths as mrt_paths

    return Path(mrt_paths.magenta_home()) / "checkpoints" / "mrt3_base.safetensors"


def resolve_codebook_path(
    codebook_path: Path | str | None = None,
    *,
    config_path: Path | None = None,
    magenta_home: Path | str | None = None,
) -> Path:
    """Resolve cached `.npy` codebook path from CLI flag, YAML config, env, or MusicCoCa dir."""
    if codebook_path is not None and str(codebook_path).strip():
        return Path(codebook_path).expanduser()
    cfg = _load_yaml_paths(config_path)
    for key in ("codebook_path", "codebook"):
        val = cfg.get(key)
        if isinstance(val, str) and val.strip():
            return Path(val).expanduser()
    env_cb = os.environ.get("MRT3_CODEBOOK_PATH", "").strip()
    if env_cb:
        return Path(env_cb).expanduser()
    if magenta_home is not None and str(magenta_home).strip():
        return Path(magenta_home).expanduser() / "resources" / "musiccoca" / CODEBOOK_FILENAME
    cfg_home = cfg.get("magenta_home")
    if isinstance(cfg_home, str) and cfg_home.strip():
        return Path(cfg_home).expanduser() / "resources" / "musiccoca" / CODEBOOK_FILENAME
    from magenta_rt import paths as mrt_paths

    return Path(mrt_paths.musiccoca_dir()) / CODEBOOK_FILENAME


def extract_codebook_from_checkpoint(checkpoint_path: Path) -> np.ndarray:
    """Read ONLY the MusicCoCa dequantizer table from `mrt3_base.safetensors` on CPU.

    Returns a contiguous float32 array of shape `(12, 1024, 768)`.
    """
    from safetensors import safe_open

    ckpt = Path(checkpoint_path)
    assert ckpt.is_file(), f"Checkpoint not found: {ckpt}"
    with safe_open(str(ckpt), framework="numpy", device="cpu") as f:
        keys = f.keys()
        assert CODEBOOK_TENSOR_KEY in keys, (
            f"Missing tensor {CODEBOOK_TENSOR_KEY!r} in {ckpt}"
        )
        raw = np.asarray(f.get_tensor(CODEBOOK_TENSOR_KEY), dtype=np.float32)

    expected_rows = CODEBOOK_LEVELS * CODEBOOK_RAW_VOCAB
    assert raw.ndim == 2 and raw.shape[0] == expected_rows, (
        f"Unexpected codebook tensor shape {raw.shape}; expected ({expected_rows}, D)"
    )
    dim = int(raw.shape[1])
    reshaped = raw.reshape(CODEBOOK_LEVELS, CODEBOOK_RAW_VOCAB, dim)
    cb = np.ascontiguousarray(
        reshaped[:, CODEBOOK_RESERVED_OFFSET : CODEBOOK_RESERVED_OFFSET + CODEBOOK_VOCAB, :],
        dtype=np.float32,
    )
    assert cb.shape == (CODEBOOK_LEVELS, CODEBOOK_VOCAB, dim)
    assert np.isfinite(cb).all(), "Extracted codebook contains non-finite values"
    return cb


def load_codebook(path: Path) -> np.ndarray:
    """Load and validate a cached MusicCoCa RVQ codebook `.npy`."""
    p = Path(path)
    assert p.is_file(), f"Codebook file not found: {p}"
    cb = np.ascontiguousarray(np.load(str(p)), dtype=np.float32)
    assert cb.ndim == 3 and cb.shape[0] == CODEBOOK_LEVELS and cb.shape[1] == CODEBOOK_VOCAB, (
        f"Unexpected codebook shape {cb.shape}; expected ({CODEBOOK_LEVELS}, {CODEBOOK_VOCAB}, D)"
    )
    assert np.isfinite(cb).all(), "Loaded codebook contains non-finite values"
    return cb


def save_codebook_atomic(path: Path, codebook: np.ndarray) -> Path:
    """Atomically write `(12, 1024, D)` float32 codebook `.npy`."""
    cb = np.ascontiguousarray(codebook, dtype=np.float32)
    assert cb.ndim == 3 and cb.shape[0] == CODEBOOK_LEVELS and cb.shape[1] == CODEBOOK_VOCAB
    assert np.isfinite(cb).all()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.{uuid.uuid4().hex[:10]}.tmp.npy"
    try:
        np.save(str(tmp), cb)
        os.replace(tmp, out)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return out


def rvq_tokenize(codebook: np.ndarray, embedding: np.ndarray) -> list[int]:
    """Pure-NumPy 12-level residual vector quantizer matching MusicCoCa TFLite."""
    assert codebook.ndim == 3 and codebook.shape[0] == CODEBOOK_LEVELS
    vec = l2_normalize(embedding).astype(np.float32, copy=True)
    assert vec.shape == (codebook.shape[2],), (
        f"Embedding dim {vec.shape} does not match codebook dim {codebook.shape[2]}"
    )
    residual = vec.copy()
    tokens: list[int] = []
    for level in range(CODEBOOK_LEVELS):
        table = codebook[level]
        diff = table - residual[None, :]
        dists = np.einsum("ij,ij->i", diff, diff)
        idx = int(np.argmin(dists))
        tokens.append(idx)
        residual = residual - table[idx]
    return validate_tokens(tokens)


def rvq_tokenize_batch(codebook: np.ndarray, embeddings: Sequence[np.ndarray] | np.ndarray) -> list[list[int]]:
    """Quantize a sequence/batch of embeddings with `rvq_tokenize`."""
    return [rvq_tokenize(codebook, np.asarray(e, dtype=np.float32)) for e in embeddings]


def decode_tokens_to_embedding(codebook: np.ndarray, tokens: Sequence[int]) -> np.ndarray:
    """Reconstruct a unit-norm style embedding by summing the first `len(tokens)` codewords."""
    assert codebook.ndim == 3
    n_tok = len(tokens)
    assert 1 <= n_tok <= codebook.shape[0], (
        f"Expected 1..{codebook.shape[0]} tokens, got {n_tok}"
    )
    acc = np.zeros((codebook.shape[2],), dtype=np.float64)
    for level, raw_tok in enumerate(tokens):
        tok = int(raw_tok)
        assert 0 <= tok < codebook.shape[1], (
            f"Token[{level}]={tok} out of bounds [0, {codebook.shape[1] - 1}]"
        )
        acc += codebook[level, tok].astype(np.float64)
    return l2_normalize(acc)


def verify_codebook_against_encoder(
    codebook: np.ndarray,
    embeddings: Sequence[np.ndarray],
    encoder: StyleEncoder,
    *,
    min_embeddings: int = 100,
) -> dict[str, Any]:
    """Assert `rvq_tokenize` reproduces `encoder.tokenize` exactly on `>= min_embeddings` vectors."""
    n = len(embeddings)
    assert n >= min_embeddings, (
        f"Need at least {min_embeddings} real embeddings to verify codebook, got {n}"
    )
    exact_matches = 0
    mismatches: list[tuple[int, list[int], list[int]]] = []
    for idx, emb in enumerate(embeddings):
        got = rvq_tokenize(codebook, emb)
        expected = validate_tokens(encoder.tokenize(emb))
        if got == expected:
            exact_matches += 1
        else:
            mismatches.append((idx, got, expected))
    assert not mismatches, (
        f"NumPy RVQ disagreed with LiveMusicCoCaEncoder.tokenize on "
        f"{len(mismatches)}/{n} embeddings (first mismatch idx={mismatches[0][0]}: "
        f"got={mismatches[0][1]} expected={mismatches[0][2]})"
    )
    return {"checked": n, "exact_matches": exact_matches, "mismatches": 0}


def collect_real_embeddings_from_index(
    index_path: Path,
    encoder: StyleEncoder,
    *,
    count: int = 100,
) -> list[np.ndarray]:
    """Render and embed `count` real audio windows from a Prompt Roulette SQLite index."""
    from mrt3_goose.prompts.index_store import PromptIndexStore
    from mrt3_goose.prompts.window_scorer import render_snippet_raw_48k

    store = PromptIndexStore(Path(index_path))
    embeddings: list[np.ndarray] = []
    with store._connect() as conn:
        rows = conn.execute(
            """
            SELECT t.source_path, t.source_mode, w.start_sec
            FROM windows w
            JOIN tracks t ON t.track_id = w.track_id
            WHERE w.dismissed = 0
            ORDER BY w.window_id ASC
            """
        ).fetchall()
    for source_path_str, source_mode, start_sec in rows:
        if len(embeddings) >= count:
            break
        src = Path(str(source_path_str))
        if not src.exists():
            continue
        try:
            audio = render_snippet_raw_48k(
                src,
                source_mode=str(source_mode),
                start_sec=float(start_sec),
                duration_sec=MUSICCOCA_CLIP_SEC,
                other_gain_db=0.0,
            )
            emb = l2_normalize(encoder.embed_audio(audio))
            embeddings.append(emb)
        except Exception:
            continue
    return embeddings


def build_codebook_artifact(
    checkpoint_path: Path,
    output_path: Path,
    *,
    index_path: Path | None = None,
    verify_count: int = 100,
    encoder: StyleEncoder | None = None,
    embeddings: Sequence[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Extract codebook from `mrt3_base.safetensors` on CPU, verify on >=100 embeddings, save `.npy`."""
    codebook = extract_codebook_from_checkpoint(checkpoint_path)
    enc = encoder or LiveMusicCoCaEncoder(lazy=False)
    if embeddings is None:
        assert index_path is not None and Path(index_path).is_file(), (
            f"Prompt index SQLite required to collect real embeddings: {index_path}"
        )
        real_embs = collect_real_embeddings_from_index(
            Path(index_path), enc, count=verify_count
        )
    else:
        real_embs = list(embeddings)
    report = verify_codebook_against_encoder(
        codebook, real_embs, enc, min_embeddings=verify_count
    )
    saved = save_codebook_atomic(output_path, codebook)
    return {
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "output": str(saved.resolve()),
        "shape": list(codebook.shape),
        **report,
    }
