"""File-based python-audio-separator wrapper with hardware-configurable device selection.

Strictly uses Separator.separate(audio_file_path) (never separate_numpy) with
use_native_fp16=True and use_soundfile=True per AGENTS.md Rule 3.5.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Protocol

from mrt3_goose.config import DemixRuntimeConfig

logger = logging.getLogger(__name__)

_STEM_ALIAS_MAP: dict[str, str] = {
    "vocals": "vocals",
    "vocal": "vocals",
    "instrumental": "instrumental",
    "no vocals": "instrumental",
    "no_vocals": "instrumental",
    "drums": "drums",
    "drum": "drums",
    "bass": "bass",
    "guitar": "guitar",
    "piano": "piano",
    "other": "other",
    "noreverb": "noreverb",
    "no reverb": "noreverb",
    "no_reverb": "noreverb",
    "dry": "noreverb",
    "reverb": "reverb",
    "no dry": "reverb",
    "no_dry": "reverb",
    "crowd": "crowd",
    "no crowd": "no_crowd",
}


class SeparationBackend(Protocol):
    """Protocol for a file-based stem separation backend."""

    @property
    def resolved_device(self) -> str: ...

    def separate_file(
        self,
        audio_path: Path,
        model_filename: str,
        output_dir: Path,
    ) -> dict[str, Path]: ...


def normalize_stem_label(raw_label: str) -> str:
    """Normalize parenthesized stem names produced by audio-separator."""
    cleaned = re.sub(r"\s+", " ", raw_label.strip().lower())
    return _STEM_ALIAS_MAP.get(cleaned, cleaned.replace(" ", "_"))


def parse_stem_label_from_path(path: Path) -> str:
    """Extract normalized stem name from an audio-separator output path like foo_(Guitar)_model."""
    matches = re.findall(r"\(([^)]+)\)", path.stem)
    if not matches:
        raise ValueError(
            f"Could not parse stem label from audio-separator output filename: {path.name}"
        )
    # audio-separator formats outputs as "<basename>_(<StemName>)_<model>.wav"
    for candidate in reversed(matches):
        norm = normalize_stem_label(candidate)
        if norm in _STEM_ALIAS_MAP.values():
            return norm
    return normalize_stem_label(matches[-1])


class AudioSeparatorBackend:
    """File-based wrapper around python-audio-separator's Separator."""

    def __init__(self, runtime: DemixRuntimeConfig) -> None:
        self.runtime = runtime
        self._separator = None
        self._resolved_device = runtime.device

    @property
    def resolved_device(self) -> str:
        return self._resolved_device

    def _ensure_separator(self, output_dir: Path):
        import torch
        from audio_separator.separator import Separator

        model_dir = Path(self.runtime.model_file_dir).resolve()
        model_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        if self._separator is None:
            sep = Separator(
                model_file_dir=str(model_dir),
                output_dir=str(output_dir),
                output_format="WAV",
                normalization_threshold=self.runtime.normalization_threshold,
                amplification_threshold=self.runtime.amplification_threshold,
                sample_rate=self.runtime.separator_sample_rate,
                use_soundfile=self.runtime.use_soundfile,
                chunk_duration=self.runtime.chunk_duration,
                use_native_fp16=self.runtime.use_native_fp16,
            )
            self._apply_device_override(sep, torch)
            self._separator = sep
        else:
            self._separator.output_dir = str(output_dir)
            if self._separator.model_instance is not None:
                self._separator.model_instance.output_dir = str(output_dir)
        return self._separator

    def _apply_device_override(self, sep, torch_mod) -> None:
        requested = self.runtime.device
        if requested == "cpu":
            sep.torch_device = torch_mod.device("cpu")
            sep.onnx_execution_provider = ["CPUExecutionProvider"]
            self._resolved_device = "cpu"
        elif requested == "mps":
            if not (hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available()):
                raise RuntimeError("Requested --device mps, but PyTorch MPS is not available.")
            sep.torch_device = torch_mod.device("mps")
            self._resolved_device = "mps"
        elif requested == "cuda":
            if not torch_mod.cuda.is_available():
                raise RuntimeError("Requested --device cuda, but CUDA is not available.")
            sep.torch_device = torch_mod.device("cuda")
            self._resolved_device = "cuda"
        else:
            self._resolved_device = str(getattr(sep.torch_device, "type", "cpu"))
        logger.info("AudioSeparatorBackend active device: %s", self._resolved_device)

    def separate_file(
        self,
        audio_path: Path,
        model_filename: str,
        output_dir: Path,
    ) -> dict[str, Path]:
        """Run file-based separation for a single checkpoint and return {stem_name: wav_path}."""
        sep = self._ensure_separator(output_dir)
        sep.load_model(model_filename=model_filename)
        # Ensure updated output_dir is applied to the freshly loaded model instance too
        sep.output_dir = str(output_dir)
        if sep.model_instance is not None:
            sep.model_instance.output_dir = str(output_dir)

        raw_outputs = sep.separate(str(audio_path))
        stems: dict[str, Path] = {}
        for out_item in raw_outputs:
            out_path = Path(out_item)
            if not out_path.is_absolute():
                out_path = output_dir / out_path
            if not out_path.exists():
                raise FileNotFoundError(
                    f"audio-separator reported output '{out_path}' which does not exist."
                )
            label = parse_stem_label_from_path(out_path)
            stems[label] = out_path
        return stems
