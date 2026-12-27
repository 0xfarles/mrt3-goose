"""YAML configuration schemas and validation for mrt3-goose pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from mrt3_goose.audio import TARGET_SAMPLE_RATE

VALID_DEVICES = frozenset({"auto", "mps", "cuda", "cpu"})
VALID_COMBINE_STRATEGIES = frozenset({"direct", "avg_fft", "min_fft"})
VALID_CODEC_BACKENDS = frozenset({"auto", "mlx", "jax"})
VALID_DTYPES = frozenset({"float32", "bfloat16", "float16"})
VALID_LORA_SCOPES = frozenset(
    {
        "depth_decoder",
        "temporal_decoder",
        "temporal_decoder_and_depth",
        "temporal_decoder_and_encoder",
        "all_transformers",
    }
)
VALID_CORRUPTION_MODES = frozenset({"random_token", "sos"})
CANONICAL_ROLE_NAMES: tuple[str, ...] = (
    "bass",
    "drums",
    "other",
    "bass+drums",
    "bass+other",
    "drums+other",
    "bass+drums+other",
)

DEFAULT_CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"
DEFAULT_DEMIX_CONFIG_PATH = DEFAULT_CONFIGS_DIR / "demix_default.yaml"
DEFAULT_QA_CONFIG_PATH = DEFAULT_CONFIGS_DIR / "qa_default.yaml"
DEFAULT_AUGMENT_CONFIG_PATH = DEFAULT_CONFIGS_DIR / "augment_default.yaml"
DEFAULT_TOKENIZE_CONFIG_PATH = DEFAULT_CONFIGS_DIR / "tokenize_default.yaml"
DEFAULT_TRAIN_CONFIG_PATH = DEFAULT_CONFIGS_DIR / "train_lora_default.yaml"
DEFAULT_GATE3_CONFIG_PATH = DEFAULT_CONFIGS_DIR / "train_gate3_overfit.yaml"


@dataclass(frozen=True)
class DemixRuntimeConfig:
    device: str = "auto"
    use_native_fp16: bool = True
    use_soundfile: bool = True
    separator_sample_rate: int = 44_100
    normalization_threshold: float = 1.0
    amplification_threshold: float = 0.0
    chunk_duration: float | None = None
    model_file_dir: str = "models/audio-separator"
    keep_intermediates: bool = False

    def __post_init__(self) -> None:
        if self.device not in VALID_DEVICES:
            raise ValueError(
                f"Invalid device '{self.device}'. Expected one of {sorted(VALID_DEVICES)}."
            )
        if self.separator_sample_rate <= 0:
            raise ValueError("separator_sample_rate must be positive.")
        if self.chunk_duration is not None and self.chunk_duration <= 0:
            raise ValueError("chunk_duration must be positive when set.")


@dataclass(frozen=True)
class SingleModelStageConfig:
    model: str

    def __post_init__(self) -> None:
        if not self.model or not self.model.strip():
            raise ValueError("Stage model filename cannot be empty.")


@dataclass(frozen=True)
class Stage2Config:
    models: tuple[str, ...]
    weights: tuple[float, ...] | None = None
    guitar_strategy: str = "direct"
    other_strategy: str = "direct"
    stft_n_fft: int = 4096
    stft_hop_length: int = 1024

    def __post_init__(self) -> None:
        if not self.models:
            raise ValueError("Stage 2 requires at least one model checkpoint.")
        if self.guitar_strategy not in VALID_COMBINE_STRATEGIES:
            raise ValueError(
                f"Invalid guitar_strategy '{self.guitar_strategy}'. "
                f"Allowed: {sorted(VALID_COMBINE_STRATEGIES)} (Rule 3.6 bans custom subtractors)."
            )
        if self.other_strategy not in VALID_COMBINE_STRATEGIES:
            raise ValueError(
                f"Invalid other_strategy '{self.other_strategy}'. "
                f"Allowed: {sorted(VALID_COMBINE_STRATEGIES)} (Rule 3.6 bans custom subtractors)."
            )
        if self.weights is not None:
            if len(self.weights) != len(self.models):
                raise ValueError(
                    f"Stage 2 weights length ({len(self.weights)}) must match models "
                    f"length ({len(self.models)})."
                )
            if any(w <= 0 for w in self.weights):
                raise ValueError("All Stage 2 weights must be > 0.")
        if self.stft_n_fft <= 0 or self.stft_hop_length <= 0:
            raise ValueError("STFT n_fft and hop_length must be positive.")


@dataclass(frozen=True)
class DereverbConfig:
    enabled: bool = False
    model: str = "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt"


@dataclass(frozen=True)
class DemixProfileConfig:
    name: str
    stage1_vocals: SingleModelStageConfig
    stage1_rhythm: SingleModelStageConfig
    stage2_guitar_keys: Stage2Config
    dereverb_other: DereverbConfig = field(default_factory=DereverbConfig)

    def all_checkpoints(self) -> list[str]:
        """Return ordered unique checkpoint filenames used by this profile."""
        ordered: list[str] = [
            self.stage1_vocals.model,
            self.stage1_rhythm.model,
            *self.stage2_guitar_keys.models,
        ]
        if self.dereverb_other.enabled:
            ordered.append(self.dereverb_other.model)
        return list(dict.fromkeys(ordered))


@dataclass(frozen=True)
class DemixConfig:
    target_sample_rate: int = TARGET_SAMPLE_RATE
    output_subtype: str = "PCM_24"
    max_parity_delta_samples: int = 4_800
    runtime: DemixRuntimeConfig = field(default_factory=DemixRuntimeConfig)
    profiles: dict[str, DemixProfileConfig] = field(default_factory=dict)

    def __post_init__(self) -> None:
        assert self.target_sample_rate == TARGET_SAMPLE_RATE, (
            f"target_sample_rate must be {TARGET_SAMPLE_RATE} Hz per AGENTS.md."
        )
        if not self.profiles:
            raise ValueError("DemixConfig must define at least one profile.")

    def get_profile(self, name: str) -> DemixProfileConfig:
        if name not in self.profiles:
            raise KeyError(
                f"Unknown demix profile '{name}'. Available: {sorted(self.profiles.keys())}"
            )
        return self.profiles[name]


@dataclass(frozen=True)
class SlicerConfig:
    frame_ms: float = 100.0
    hop_ms: float = 50.0
    vocal_threshold_dbfs: float = -30.0
    min_music_dbfs: float = -45.0
    pad_before_vocal_sec: float = 1.5
    pad_after_vocal_sec: float = 2.0
    bridge_vocal_gap_sec: float = 3.0
    min_duration_sec: float = 60.0
    max_duration_sec: float = 240.0

    def __post_init__(self) -> None:
        if self.frame_ms <= 0 or self.hop_ms <= 0:
            raise ValueError("frame_ms and hop_ms must be > 0.")
        if self.min_duration_sec <= 0:
            raise ValueError("min_duration_sec must be > 0.")
        if self.max_duration_sec < self.min_duration_sec:
            raise ValueError("max_duration_sec must be >= min_duration_sec.")
        if self.pad_before_vocal_sec < 0 or self.pad_after_vocal_sec < 0:
            raise ValueError("Vocal padding values must be >= 0.")


@dataclass(frozen=True)
class BleedBucketsConfig:
    green_max_coherence: float = 0.25
    green_max_leakage_dbfs: float = -42.0
    red_min_coherence: float = 0.48
    red_min_leakage_dbfs: float = -30.0
    green_max_reverse_coherence: float = 0.25
    red_min_reverse_coherence: float = 0.45
    green_max_worst_5s_coherence: float = 0.25
    red_min_worst_5s_coherence: float = 0.55
    green_continuous_keys_max_coherence: float = 0.15
    green_continuous_keys_max_leakage_dbfs: float = -12.0
    max_other_bass_coherence: float = 1.0
    max_other_drums_coherence: float = 1.0
    min_other_rms_dbfs: float = -70.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.green_max_coherence < self.red_min_coherence <= 1.0):
            raise ValueError(
                "Expected 0 <= green_max_coherence < red_min_coherence <= 1.0."
            )
        if not (
            0.0 <= self.green_max_reverse_coherence < self.red_min_reverse_coherence <= 1.0
        ):
            raise ValueError(
                "Expected 0 <= green_max_reverse_coherence < red_min_reverse_coherence <= 1.0."
            )
        if not (
            0.0 <= self.green_max_worst_5s_coherence < self.red_min_worst_5s_coherence <= 1.0
        ):
            raise ValueError(
                "Expected 0 <= green_max_worst_5s_coherence < red_min_worst_5s_coherence <= 1.0."
            )
        if not (0.0 <= self.green_continuous_keys_max_coherence <= self.green_max_coherence):
            raise ValueError(
                "Expected 0 <= green_continuous_keys_max_coherence <= green_max_coherence."
            )
        if self.green_max_leakage_dbfs >= self.red_min_leakage_dbfs:
            raise ValueError("Expected green_max_leakage_dbfs < red_min_leakage_dbfs.")
        if not (
            self.green_max_leakage_dbfs
            < self.green_continuous_keys_max_leakage_dbfs
            <= 0.0
        ):
            raise ValueError(
                "Expected green_max_leakage_dbfs < green_continuous_keys_max_leakage_dbfs <= 0.0."
            )
        if not (0.0 < self.max_other_bass_coherence <= 1.0):
            raise ValueError("Expected 0 < max_other_bass_coherence <= 1.0.")
        if not (0.0 < self.max_other_drums_coherence <= 1.0):
            raise ValueError("Expected 0 < max_other_drums_coherence <= 1.0.")


@dataclass(frozen=True)
class BleedConfig:
    n_fft: int = 4096
    hop_length: int = 1024
    freq_min_hz: float = 300.0
    freq_max_hz: float = 4000.0
    guitar_active_dbfs: float = -20.0
    other_active_dbfs: float = -25.0
    silent_region_quantile: float = 0.15
    noise_floor_dbfs: float = -75.0
    worst_window_sec: float = 5.0
    worst_window_hop_sec: float = 0.5
    buckets: BleedBucketsConfig = field(default_factory=BleedBucketsConfig)

    def __post_init__(self) -> None:
        if self.n_fft <= 0 or self.hop_length <= 0:
            raise ValueError("n_fft and hop_length must be > 0.")
        if not (0.0 < self.freq_min_hz < self.freq_max_hz <= TARGET_SAMPLE_RATE / 2):
            raise ValueError("Invalid collision frequency band.")
        if not (0.0 < self.silent_region_quantile < 1.0):
            raise ValueError("silent_region_quantile must be in (0, 1).")
        if self.worst_window_sec <= 0 or self.worst_window_hop_sec <= 0:
            raise ValueError("worst_window_sec and worst_window_hop_sec must be > 0.")


@dataclass(frozen=True)
class QAConfig:
    sample_rate: int = TARGET_SAMPLE_RATE
    slicer: SlicerConfig = field(default_factory=SlicerConfig)
    bleed: BleedConfig = field(default_factory=BleedConfig)

    def __post_init__(self) -> None:
        assert self.sample_rate == TARGET_SAMPLE_RATE, (
            f"QA sample_rate must be {TARGET_SAMPLE_RATE} Hz per AGENTS.md."
        )


@dataclass(frozen=True)
class TokenizeConfig:
    sample_rate: int = TARGET_SAMPLE_RATE
    frame_rate_hz: int = 25
    frame_samples: int = 1920
    input_rvq_levels: int = 8
    target_rvq_levels: int = 12
    style_rvq_levels: int = 12
    codebook_size: int = 1024
    lookahead_frames: int = 8
    trim_edge_frames: int = 0
    roles: tuple[str, ...] = (
        "bass",
        "drums",
        "other",
        "bass+drums",
        "bass+other",
        "drums+other",
        "bass+drums+other",
    )
    style_clip_sec: float = 10.0
    style_hop_sec: float = 5.0
    style_sample_rate: int = 16_000
    backend: str = "auto"
    include_buckets: tuple[str, ...] = ("green",)
    include_audit_decisions: tuple[str, ...] = ("keep",)
    demix_profile: str = "unknown"
    other_gain_db: float = 0.0
    mix_attenuation_db: float = 0.0
    out_dir: str = "data/shards"

    def __post_init__(self) -> None:
        assert self.sample_rate == TARGET_SAMPLE_RATE, (
            f"Tokenize sample_rate must be {TARGET_SAMPLE_RATE} Hz per AGENTS.md."
        )
        assert self.frame_rate_hz == 25, f"MRT3 requires 25 Hz framing, got {self.frame_rate_hz}"
        assert self.frame_samples == self.sample_rate // self.frame_rate_hz == 1920
        assert self.input_rvq_levels == 8, (
            f"Expected 8 input RVQ levels, got {self.input_rvq_levels}"
        )
        assert self.target_rvq_levels == 12, (
            f"Expected 12 target RVQ levels, got {self.target_rvq_levels}"
        )
        assert self.style_rvq_levels == 12, (
            f"Expected 12 style RVQ levels, got {self.style_rvq_levels}"
        )
        assert self.codebook_size == 1024, f"Expected codebook_size=1024, got {self.codebook_size}"
        if self.lookahead_frames < 0 or self.trim_edge_frames < 0:
            raise ValueError("lookahead_frames and trim_edge_frames must be >= 0.")
        if not self.roles:
            raise ValueError("TokenizeConfig.roles must contain at least one role.")
        valid_roles = {
            "bass",
            "drums",
            "other",
            "bass+drums",
            "bass+other",
            "drums+other",
            "bass+drums+other",
        }
        unknown = [r for r in self.roles if r not in valid_roles]
        if unknown:
            raise ValueError(f"Unknown roles in TokenizeConfig: {unknown}")
        if self.backend not in VALID_CODEC_BACKENDS:
            raise ValueError(
                f"Invalid codec backend '{self.backend}'. "
                f"Expected one of {sorted(VALID_CODEC_BACKENDS)}."
            )
        if self.style_clip_sec <= 0 or self.style_hop_sec <= 0:
            raise ValueError("style_clip_sec and style_hop_sec must be > 0.")
        if self.style_sample_rate != 16_000:
            raise ValueError(f"MusicCoCa requires 16000 Hz audio, got {self.style_sample_rate}.")


def _read_yaml(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping at {path}, got {type(raw).__name__}.")
    return raw


def load_demix_config(path: Path | None = None) -> DemixConfig:
    """Load and validate a demix YAML configuration file."""
    cfg_path = Path(path) if path is not None else DEFAULT_DEMIX_CONFIG_PATH
    raw = _read_yaml(cfg_path)
    runtime_raw = raw.get("runtime", {})
    runtime = DemixRuntimeConfig(**runtime_raw)

    profiles: dict[str, DemixProfileConfig] = {}
    for prof_name, prof_raw in raw.get("profiles", {}).items():
        s2_raw = dict(prof_raw["stage2_guitar_keys"])
        s2_raw["models"] = tuple(s2_raw["models"])
        if s2_raw.get("weights") is not None:
            s2_raw["weights"] = tuple(float(w) for w in s2_raw["weights"])
        profiles[prof_name] = DemixProfileConfig(
            name=prof_name,
            stage1_vocals=SingleModelStageConfig(**prof_raw["stage1_vocals"]),
            stage1_rhythm=SingleModelStageConfig(**prof_raw["stage1_rhythm"]),
            stage2_guitar_keys=Stage2Config(**s2_raw),
            dereverb_other=DereverbConfig(**prof_raw.get("dereverb_other", {})),
        )

    return DemixConfig(
        target_sample_rate=int(raw.get("target_sample_rate", TARGET_SAMPLE_RATE)),
        output_subtype=str(raw.get("output_subtype", "PCM_24")),
        max_parity_delta_samples=int(raw.get("max_parity_delta_samples", 4_800)),
        runtime=runtime,
        profiles=profiles,
    )


def load_qa_config(path: Path | None = None) -> QAConfig:
    """Load and validate a QA YAML configuration file."""
    cfg_path = Path(path) if path is not None else DEFAULT_QA_CONFIG_PATH
    raw = _read_yaml(cfg_path)
    slicer = SlicerConfig(**raw.get("slicer", {}))
    bleed_raw = dict(raw.get("bleed", {}))
    buckets = BleedBucketsConfig(**bleed_raw.pop("buckets", {}))
    bleed = BleedConfig(**bleed_raw, buckets=buckets)
    return QAConfig(
        sample_rate=int(raw.get("sample_rate", TARGET_SAMPLE_RATE)),
        slicer=slicer,
        bleed=bleed,
    )


def load_tokenize_config(path: Path | None = None) -> TokenizeConfig:
    """Load and validate a pre-tokenization YAML configuration file."""
    cfg_path = Path(path) if path is not None else DEFAULT_TOKENIZE_CONFIG_PATH
    raw = dict(_read_yaml(cfg_path))
    if "roles" in raw and raw["roles"] is not None:
        raw["roles"] = tuple(str(r) for r in raw["roles"])
    if "include_buckets" in raw and raw["include_buckets"] is not None:
        raw["include_buckets"] = tuple(str(b) for b in raw["include_buckets"])
    if "include_audit_decisions" in raw and raw["include_audit_decisions"] is not None:
        raw["include_audit_decisions"] = tuple(str(d) for d in raw["include_audit_decisions"])
    return TokenizeConfig(**raw)


@dataclass(frozen=True)
class AugmentConfig:
    """Configuration for locked multi-stem Rubber Band pitch-shift augmentation."""

    sample_rate: int = TARGET_SAMPLE_RATE
    output_subtype: str = "PCM_24"
    semitones: tuple[float, ...] = (-2.0, -1.0, 1.0, 2.0)
    crispness: int = 5
    preserve_formant: bool = False
    shift_drums: bool = True
    max_parity_delta_samples: int = 256
    rubberband_bin: str = "rubberband"
    include_buckets: tuple[str, ...] = ("green",)
    include_audit_decisions: tuple[str, ...] = ("keep",)
    out_dir: str = "data/slices_augmented"

    def __post_init__(self) -> None:
        assert self.sample_rate == TARGET_SAMPLE_RATE, (
            f"Augment sample_rate must be {TARGET_SAMPLE_RATE} Hz per AGENTS.md."
        )
        if not self.semitones:
            raise ValueError("AugmentConfig.semitones must contain at least one non-zero shift.")
        for st in self.semitones:
            if float(st) == 0.0:
                raise ValueError("Semitone shift of 0.0 is invalid; omit unshifted copies.")
            if abs(float(st)) > 6.0:
                raise ValueError(
                    f"Semitone shift {st} exceeds safe musical range [-6, +6] semitones."
                )
        if not (0 <= self.crispness <= 6):
            raise ValueError(f"Rubber Band crispness must be in [0, 6], got {self.crispness}.")
        if self.max_parity_delta_samples < 0:
            raise ValueError("max_parity_delta_samples must be >= 0.")


@dataclass(frozen=True)
class TrainLoRASpec:
    """Pure-Python LoRA config section (zero JAX import in config.py)."""

    rank: int = 16
    alpha: float = 32.0
    target_scope: str = "temporal_decoder"
    include_self_attention: bool = True
    include_cross_attention: bool = True
    include_ffn: bool = True
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.rank <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {self.rank}.")
        if self.alpha <= 0.0:
            raise ValueError(f"LoRA alpha must be > 0, got {self.alpha}.")
        if self.target_scope not in VALID_LORA_SCOPES:
            raise ValueError(
                f"Invalid target_scope '{self.target_scope}'. "
                f"Expected one of {sorted(VALID_LORA_SCOPES)}."
            )
        if not (
            self.include_self_attention or self.include_cross_attention or self.include_ffn
        ):
            raise ValueError("At least one LoRA projection family must be enabled.")
        if self.dtype not in VALID_DTYPES:
            raise ValueError(f"Invalid LoRA dtype '{self.dtype}'.")


@dataclass(frozen=True)
class TrainDataConfig:
    """Dataset sampling, energy-state balance, guidance range, and MusicCoCa masking."""

    window_frames: int = 500
    trim_edge_frames: int = 0
    val_fraction: float = 0.15
    split_seed: int = 42
    explicit_val_tracks: tuple[str, ...] = ()
    energy_weights: dict[str, float] = field(
        default_factory=lambda: {
            "groove": 0.40,
            "build": 0.30,
            "quiet": 0.15,
            "peak": 0.15,
        }
    )
    roles: tuple[str, ...] = CANONICAL_ROLE_NAMES
    role_weights: dict[str, float] | None = None
    style_range: tuple[float, float] = (-1.0, 4.0)
    audio_range: tuple[float, float] = (0.0, 2.0)
    role_range: tuple[float, float] = (-1.0, 4.0)
    style_mask_prob: float = 0.15
    guitar_mask_prob: float = 0.05
    role_mask_prob: float = 0.20
    style_suffix_prob_k4: float = 0.0
    style_suffix_prob_k6: float = 0.50
    style_suffix_prob_k12: float = 0.35
    frozen_style_prob: float = 0.0
    allow_missing_explicit_val: bool = False
    max_shifted_prob: float | None = None
    eval_num_batches: int = 4

    def __post_init__(self) -> None:
        if self.window_frames <= 0:
            raise ValueError(f"window_frames must be > 0, got {self.window_frames}.")
        if self.trim_edge_frames < 0:
            raise ValueError("trim_edge_frames must be >= 0.")
        if not (0.0 <= self.val_fraction < 1.0):
            raise ValueError(f"val_fraction must be in [0, 1), got {self.val_fraction}.")
        if not self.roles:
            raise ValueError("TrainDataConfig.roles cannot be empty.")
        unknown = [r for r in self.roles if r not in CANONICAL_ROLE_NAMES]
        if unknown:
            raise ValueError(f"Unknown roles in TrainDataConfig: {unknown}")
        if self.role_weights is not None:
            for r, w in self.role_weights.items():
                if r not in CANONICAL_ROLE_NAMES:
                    raise ValueError(f"Unknown role '{r}' in role_weights.")
                if w < 0.0:
                    raise ValueError(f"Negative role weight for '{r}': {w}")
            if sum(self.role_weights.get(r, 0.0) for r in self.roles) <= 0.0:
                raise ValueError("role_weights must assign positive mass to active roles.")
        if any(w < 0.0 for w in self.energy_weights.values()):
            raise ValueError("energy_weights must be non-negative.")
        if self.style_range[0] > self.style_range[1]:
            raise ValueError(f"Invalid style_range {self.style_range}.")
        if self.audio_range[0] > self.audio_range[1]:
            raise ValueError(f"Invalid audio_range {self.audio_range}.")
        if self.role_range[0] > self.role_range[1]:
            raise ValueError(f"Invalid role_range {self.role_range}.")
        for name, p in (
            ("style_mask_prob", self.style_mask_prob),
            ("guitar_mask_prob", self.guitar_mask_prob),
            ("role_mask_prob", self.role_mask_prob),
            ("style_suffix_prob_k4", self.style_suffix_prob_k4),
            ("style_suffix_prob_k6", self.style_suffix_prob_k6),
            ("style_suffix_prob_k12", self.style_suffix_prob_k12),
            ("frozen_style_prob", self.frozen_style_prob),
        ):
            if not (0.0 <= p <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {p}.")
        if (
            self.style_suffix_prob_k4 + self.style_suffix_prob_k6 + self.style_suffix_prob_k12
            > 1.0 + 1e-9
        ):
            raise ValueError(
                "style_suffix_prob_k4 + style_suffix_prob_k6 + style_suffix_prob_k12 "
                "cannot exceed 1.0."
            )
        if self.max_shifted_prob is not None and not (0.0 <= self.max_shifted_prob <= 1.0):
            raise ValueError(
                f"max_shifted_prob must be in [0, 1] or None, got {self.max_shifted_prob}."
            )
        if self.eval_num_batches <= 0:
            raise ValueError("eval_num_batches must be > 0.")


@dataclass(frozen=True)
class TrainOptimConfig:
    """Optimizer and LR schedule hyperparameters for LoRA AdamW updates."""

    learning_rate: float = 1e-4
    min_learning_rate: float = 1e-5
    warmup_steps: int = 100
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    adam_b1: float = 0.9
    adam_b2: float = 0.999
    adam_eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0.")
        if self.min_learning_rate < 0.0 or self.min_learning_rate > self.learning_rate:
            raise ValueError("min_learning_rate must be in [0, learning_rate].")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0.")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be >= 0.")
        if self.grad_clip_norm <= 0.0:
            raise ValueError("grad_clip_norm must be > 0.")


@dataclass(frozen=True)
class TrainLoopConfig:
    """Execution, precision, rematerialization, responsiveness guards, and checkpointing."""

    max_steps: int = 3000
    micro_batch_size: int = 2
    grad_accum_steps: int = 4
    compute_dtype: str = "bfloat16"
    base_param_dtype: str = "bfloat16"
    remat: bool = True
    dad_alpha: float | None = None
    eval_dad_alpha: float | None = None
    dropout_enabled: bool = True
    decoder_token_dropout_prob: float = 0.15
    decoder_corruption_mode: str = "random_token"
    mask_invalid_codebook_logits: bool = False
    log_every: int = 10
    eval_every: int = 100
    save_every: int = 250
    seed: int = 42
    out_dir: str = "data/checkpoints/lora_run"

    def __post_init__(self) -> None:
        if self.max_steps <= 0:
            raise ValueError("max_steps must be > 0.")
        if self.micro_batch_size <= 0 or self.grad_accum_steps <= 0:
            raise ValueError("micro_batch_size and grad_accum_steps must be > 0.")
        if self.compute_dtype not in VALID_DTYPES:
            raise ValueError(f"Invalid compute_dtype '{self.compute_dtype}'.")
        if self.base_param_dtype not in VALID_DTYPES:
            raise ValueError(f"Invalid base_param_dtype '{self.base_param_dtype}'.")
        if self.dad_alpha is not None and not (0.0 < self.dad_alpha <= 1.0):
            raise ValueError(f"dad_alpha must be in (0, 1] or None, got {self.dad_alpha}.")
        if self.eval_dad_alpha is not None and not (0.0 < self.eval_dad_alpha <= 1.0):
            raise ValueError(
                f"eval_dad_alpha must be in (0, 1] or None, got {self.eval_dad_alpha}."
            )
        if not (0.0 <= self.decoder_token_dropout_prob <= 1.0):
            raise ValueError("decoder_token_dropout_prob must be in [0, 1].")
        if self.decoder_corruption_mode not in VALID_CORRUPTION_MODES:
            raise ValueError(
                f"Invalid decoder_corruption_mode '{self.decoder_corruption_mode}'."
            )
        if self.log_every <= 0 or self.eval_every <= 0 or self.save_every <= 0:
            raise ValueError("log_every, eval_every, and save_every must be > 0.")


@dataclass(frozen=True)
class TrainConfig:
    """Top-level configuration for JAX/Flax MRT3 LoRA SFT training."""

    shards_dir: str = "data/shards"
    lora: TrainLoRASpec = field(default_factory=TrainLoRASpec)
    data: TrainDataConfig = field(default_factory=TrainDataConfig)
    optim: TrainOptimConfig = field(default_factory=TrainOptimConfig)
    loop: TrainLoopConfig = field(default_factory=TrainLoopConfig)


def load_augment_config(path: Path | None = None) -> AugmentConfig:
    """Load and validate a pitch-shift augmentation YAML configuration file."""
    cfg_path = Path(path) if path is not None else DEFAULT_AUGMENT_CONFIG_PATH
    raw = dict(_read_yaml(cfg_path))
    if "semitones" in raw and raw["semitones"] is not None:
        raw["semitones"] = tuple(float(s) for s in raw["semitones"])
    if "include_buckets" in raw and raw["include_buckets"] is not None:
        raw["include_buckets"] = tuple(str(b) for b in raw["include_buckets"])
    if "include_audit_decisions" in raw and raw["include_audit_decisions"] is not None:
        raw["include_audit_decisions"] = tuple(str(d) for d in raw["include_audit_decisions"])
    return AugmentConfig(**raw)


def load_train_config(path: Path | None = None) -> TrainConfig:
    """Load and validate a LoRA training YAML configuration file."""
    cfg_path = Path(path) if path is not None else DEFAULT_TRAIN_CONFIG_PATH
    raw = dict(_read_yaml(cfg_path))

    lora_cfg = TrainLoRASpec(**raw.get("lora", {}))

    data_raw = dict(raw.get("data", {}))
    if "explicit_val_tracks" in data_raw and data_raw["explicit_val_tracks"] is not None:
        data_raw["explicit_val_tracks"] = tuple(str(t) for t in data_raw["explicit_val_tracks"])
    if "roles" in data_raw and data_raw["roles"] is not None:
        data_raw["roles"] = tuple(str(r) for r in data_raw["roles"])
    if "energy_weights" in data_raw and data_raw["energy_weights"] is not None:
        data_raw["energy_weights"] = {
            str(k): float(v) for k, v in data_raw["energy_weights"].items()
        }
    if "role_weights" in data_raw and data_raw["role_weights"] is not None:
        data_raw["role_weights"] = {
            str(k): float(v) for k, v in data_raw["role_weights"].items()
        }
    for rng_key in ("style_range", "audio_range", "role_range"):
        if rng_key in data_raw and data_raw[rng_key] is not None:
            vals = data_raw[rng_key]
            assert len(vals) == 2, f"Expected 2-element list for {rng_key}, got {vals}"
            data_raw[rng_key] = (float(vals[0]), float(vals[1]))
    data_cfg = TrainDataConfig(**data_raw)

    optim_raw = dict(raw.get("optim", {}))
    for float_key in (
        "learning_rate",
        "min_learning_rate",
        "weight_decay",
        "grad_clip_norm",
        "adam_b1",
        "adam_b2",
        "adam_eps",
    ):
        if float_key in optim_raw and optim_raw[float_key] is not None:
            optim_raw[float_key] = float(optim_raw[float_key])
    optim_cfg = TrainOptimConfig(**optim_raw)

    loop_cfg = TrainLoopConfig(**raw.get("loop", {}))
    return TrainConfig(
        shards_dir=str(raw.get("shards_dir", "data/shards")),
        lora=lora_cfg,
        data=data_cfg,
        optim=optim_cfg,
        loop=loop_cfg,
    )
