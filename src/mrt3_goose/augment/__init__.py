"""Locked multi-stem pitch-shift augmentation enforcing 48 kHz stereo parity."""

from mrt3_goose.augment.pitch_shift import (
    AugmentRecord,
    PitchShifterProtocol,
    RubberBandPitchShifter,
    augment_slices,
    format_semitone_tag,
    shift_slice_stems,
)

__all__ = [
    "AugmentRecord",
    "PitchShifterProtocol",
    "RubberBandPitchShifter",
    "augment_slices",
    "format_semitone_tag",
    "shift_slice_stems",
]
