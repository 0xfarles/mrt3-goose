"""Exercise the Python bridge without a JDK, audio host, SoundFont or MLX."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from mrt3_goose.audio import rms_dbfs
from scripts import jfugue_lab
from scripts.probe_jfugue import inputs

FRAMES = 4800


def test_settled_loop_takes_the_second_pass_and_matches_the_seam(tmp_path: Path) -> None:
    raw = tmp_path / "test.wav"
    samples = np.zeros((2 * FRAMES, 2))
    samples[:FRAMES] = [0.25, -0.25]
    samples[FRAMES:] = [0.5, -0.5]
    sf.write(raw, samples, 48000, subtype="FLOAT")
    out = jfugue_lab.settled_loop(raw, FRAMES, -24)
    assert out.shape == (FRAMES, 2)
    assert rms_dbfs(out) == pytest.approx(-24, abs=0.001)
    np.testing.assert_allclose(out[-1], out[0] / 2)
    np.testing.assert_allclose(out[:, 0], -out[:, 1])
    assert np.all(out[:-960] == out[0])
    with pytest.raises(ValueError, match="headroom"):
        jfugue_lab.settled_loop(raw, FRAMES, 0)


@pytest.mark.parametrize(
    "rate,channels,length,reason",
    [
        (44100, 2, 9600, "48 kHz"),
        (48000, 1, 9600, "stereo"),
        (48000, 2, 9599, "two complete"),
        (48000, 2, 9600, "Silent"),
    ],
)
def test_reject_bad_render(tmp_path: Path, rate, channels, length, reason) -> None:
    raw = tmp_path / "bad.wav"
    sf.write(raw, np.zeros((length, channels)), rate)
    with pytest.raises(ValueError, match=reason):
        jfugue_lab.settled_loop(raw, FRAMES, -36)


def test_studio_and_probe_preserve_the_same_history(tmp_path: Path, monkeypatch) -> None:
    bank = tmp_path / "bank"
    bank.mkdir()
    sr = 48000
    frames = 16 * sr

    # Fake only the Java bounce step. Every section has the same pad after bar six.
    def bounce(action, directory):
        assert action == "bounce" and directory == bank
        for i, name in enumerate(jfugue_lab.SECTIONS):
            pcm = np.full((frames, 2), 200, dtype="<i2")
            if i:
                pcm[: 4 * sr] += 500
                pcm[4 * sr : 12 * sr] += 500 * i
            pcm.tofile(bank / f"{name}.pcm")

    monkeypatch.setattr(jfugue_lab, "java", bounce)
    jfugue_lab.export_sections(bank, tmp_path, frames, "test", 120)
    mixes = inputs(tmp_path)
    assert list(mixes) == list(jfugue_lab.SECTIONS)
    for name, mix in mixes.items():
        assert mix.shape == (32 * sr, 2)
        assert np.array_equal(mix[: 8 * sr], mixes["pad"][: 8 * sr])
        assert np.array_equal(mix[20 * sr :], mixes["pad"][20 * sr :])
        if name != "pad":
            assert np.array_equal(mix[: 12 * sr], mixes["hats"][: 12 * sr])
            assert mix[15 * sr, 0] != mixes["pad"][15 * sr, 0]


def test_groove_tones_and_hit_tail_headroom() -> None:
    from scripts.groove_lab import voice

    raw = np.full((480000, 2), 0.1)
    pad = voice(raw, 0)
    hit = voice(raw, 5)
    assert pad.shape == hit.shape == (192000, 2)
    assert rms_dbfs(pad) == pytest.approx(-27, abs=0.001)
    assert np.max(abs(hit[:19200]).reshape(8, -1), axis=1).sum() <= 0.180001
    assert np.all(hit[19200:] == 0)
    with pytest.raises(ValueError, match="sustain"):
        voice(np.zeros_like(raw), 1)
    with pytest.raises(ValueError, match="drum"):
        voice(np.zeros_like(raw), 3)


def test_groove_control_histories_and_arrival(tmp_path: Path, monkeypatch) -> None:
    from scripts import groove_lab
    from scripts.probe_jfugue import groove_inputs

    sr = 48000

    def fake_bounce(action, directory, output):
        assert action == "demo"
        path = Path(output.split("=", 1)[1])
        path.mkdir()
        for key in ("stay", "step", "morph", "half", "pad"):
            pcm = np.zeros((sr * 32, 2), dtype="<i2")
            if key != "pad":
                pcm[: sr * 24] = 500
            if key in ("step", "morph", "half"):
                begin = {"step": 16, "morph": 8, "half": 0}[key]
                pcm[sr * begin : sr * 24] = 250
            pcm.tofile(path / (key + ".pcm"))

    monkeypatch.setattr(groove_lab, "java", fake_bounce)
    dest = tmp_path / "groove"
    groove_lab.demo(tmp_path, dest)
    mixes = groove_inputs(dest)
    assert not np.array_equal(mixes["morph"], mixes["step"])
    assert np.array_equal(mixes["morph"][16 * sr :], mixes["step"][16 * sr :])
    assert np.array_equal(mixes["half"][24 * sr :], mixes["pad"][24 * sr :])
