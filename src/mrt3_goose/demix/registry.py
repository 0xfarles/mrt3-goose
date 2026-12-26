"""Query and validate checkpoint filenames against the installed audio-separator registry."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelEntry:
    filename: str
    architecture: str
    friendly_name: str
    stems: tuple[str, ...]
    target_stem: str | None


def list_supported_models() -> dict[str, ModelEntry]:
    """Query the installed python-audio-separator registry and index entries by filename."""
    from audio_separator.separator import Separator

    sep = Separator(info_only=True)
    grouped = sep.list_supported_model_files()

    entries: dict[str, ModelEntry] = {}
    for arch, models in grouped.items():
        for friendly_name, info in models.items():
            filename = str(info["filename"])
            stems = tuple(str(s) for s in (info.get("stems") or []))
            target = info.get("target_stem")
            entries[filename] = ModelEntry(
                filename=filename,
                architecture=str(arch),
                friendly_name=str(friendly_name),
                stems=stems,
                target_stem=str(target) if target is not None else None,
            )
    return entries


def validate_checkpoints(
    checkpoints: Sequence[str],
    registry: Mapping[str, Any] | None = None,
) -> None:
    """Fail loudly if any configured checkpoint filename is absent from audio-separator."""
    supported = dict(registry) if registry is not None else list_supported_models()
    missing = [ckpt for ckpt in checkpoints if ckpt not in supported]
    if missing:
        raise ValueError(
            "Configured audio-separator checkpoint(s) not found in installed registry: "
            f"{missing}. Run `mrt3-demix --list-models` to inspect verified filenames."
        )
