#!/usr/bin/env python3
"""Verify monotonic RMS / midrange / onset ordering across exported Hello A2A glide stones.

Exports `configs/a2a_preset_packs.yaml` via standalone MusicCoCa into a local temp dir,
picks 5 evenly spaced stepping stones along the `goose_feel_it_now_gain` and
`goose_feel_it_now_dynamic` ladders, renders 25 s MLX clips across held-out guitar clips
and real `state_62` seeds, and reports step-by-step level progression + Spearman rank r.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from export_a2a_presets import LiveMusicCoCaEncoder, export_preset_packs  # noqa: E402

from mrt3_goose.export.mlx_bench_core import (  # noqa: E402
    FrontierMlxRunner,
    compute_intensity_features,
    load_stem_window,
)
from mrt3_goose.export.musiccoca_gates import compute_audio_health_stats  # noqa: E402

logger = logging.getLogger(__name__)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(
        description="Verify intermediate glide-stone level ordering via MLX."
    )
    p.add_argument("--config", type=Path, default=Path("configs/a2a_preset_packs.yaml"))
    p.add_argument("--clips-manifest", type=Path, default=Path("configs/bench_clips_24.yaml"))
    p.add_argument("--model", default="mrt3_goose_stageAplus_depth_r64_s3200_b8")
    p.add_argument(
        "--ladders",
        nargs="+",
        default=["goose_feel_it_now_gain", "goose_feel_it_now_dynamic"],
    )
    p.add_argument("--clip-ids", nargs="+", default=["rockdale", "elizabeth"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 1337])
    p.add_argument("--num-points", type=int, default=5)
    p.add_argument("--seconds", type=float, default=25.0)
    p.add_argument("--cfg-audio", type=float, default=1.2)
    p.add_argument("--out-dir", type=Path, default=Path("data/eval/mlx_frontier_bets/glide_order"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    pack_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    clips_cfg = yaml.safe_load(args.clips_manifest.read_text(encoding="utf-8"))
    clip_map = {c["clip_id"]: c for c in clips_cfg["clips"]}

    if args.dry_run:
        n_renders = len(args.ladders) * args.num_points * len(args.clip_ids) * len(args.seeds)
        print(
            f"[DRY-RUN] Would render {n_renders} MLX clips ({args.seconds}s each) "
            f"across {args.ladders}"
        )
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    presets_out = args.out_dir / "exported_presets"
    logger.info("Exporting preset packs + glide stones -> %s", presets_out)
    encoder = LiveMusicCoCaEncoder()
    export_preset_packs(pack_cfg, out_dir=presets_out, encoder=encoder, repo_root=REPO_ROOT)

    runner = FrontierMlxRunner()
    mrt = runner.get_system(args.model, 1.0)
    gtoks = {}
    for cid in args.clip_ids:
        c = clip_map[cid]
        gw = load_stem_window(
            Path(c["slice_dir"]), ("guitar",), float(c["start_sec"]), args.seconds
        )
        gtoks[cid] = runner.encode_guitar_tokens(f"go_{cid}", gw, mrt)

    report: dict[str, object] = {
        "model": args.model,
        "cfg_audio": args.cfg_audio,
        "seconds": args.seconds,
        "clip_ids": args.clip_ids,
        "seeds": args.seeds,
        "ladders": {},
    }

    for lid in args.ladders:
        manifest_path = presets_out / "ladders" / f"{lid}.json"
        ladder = json.loads(manifest_path.read_text(encoding="utf-8"))
        stones = ladder["glideSteps"]
        raw_idxs = np.round(np.linspace(0, len(stones) - 1, args.num_points)).astype(int).tolist()
        idxs = sorted(set(raw_idxs))
        step_rows = []
        for idx in idxs:
            pid = str(stones[idx])
            pos = float(idx) / float(max(len(stones) - 1, 1))
            preset_json = json.loads((presets_out / f"{pid}.json").read_text(encoding="utf-8"))
            raw_tokens = [int(t) for t in preset_json["tokens"]]

            rmss, mids, onsets = [], [], []
            for cid in args.clip_ids:
                for sd in args.seeds:
                    wav, q0, skipped, el = runner.render_batch1(
                        mlxfn_name=args.model,
                        dad_alpha=1.0,
                        guitar_tokens=gtoks[cid],
                        style=raw_tokens,
                        cfg_scales={"musiccoca": 1.4, "audio": args.cfg_audio, "role": 3.6},
                        seed=sd,
                        out_wav_path=args.out_dir / "wavs" / f"{lid}__p{idx:02d}__{cid}__s{sd}.wav",
                        out_q0_path=args.out_dir / "q0" / f"{lid}__p{idx:02d}__{cid}__s{sd}.npy",
                    )
                    # Evaluate warm tail (skip first 5s cold start)
                    tail = wav[5 * 48000 :]
                    hst = compute_audio_health_stats(tail, raw_q0=q0[125:])
                    inten = compute_intensity_features(tail)
                    rmss.append(hst.rms_dbfs)
                    mids.append(inten["mid_250_4k_db"])
                    onsets.append(inten["onset_rate_hz"])
                    logger.info(
                        "[GLIDE] %-24s pos=%.2f (%s) %-9s s=%-4d (%s) | rms=%.2f mid=%.2f ons=%.2f",
                        lid,
                        pos,
                        pid,
                        cid,
                        sd,
                        "SKIP" if skipped else f"{el:.1f}s",
                        hst.rms_dbfs,
                        inten["mid_250_4k_db"],
                        inten["onset_rate_hz"],
                    )
            step_rows.append(
                {
                    "stone_idx": idx,
                    "pos": round(pos, 3),
                    "preset_id": pid,
                    "tokens_k4": raw_tokens[:4],
                    "mean_rms_dbfs": round(float(np.mean(rmss)), 2),
                    "mean_mid_250_4k_db": round(float(np.mean(mids)), 2),
                    "mean_onset_rate_hz": round(float(np.mean(onsets)), 2),
                }
            )

        positions = [r["pos"] for r in step_rows]
        rms_vals = [r["mean_rms_dbfs"] for r in step_rows]
        mid_vals = [r["mean_mid_250_4k_db"] for r in step_rows]
        ons_vals = [r["mean_onset_rate_hz"] for r in step_rows]
        rho_rms = float(spearmanr(positions, rms_vals).statistic)
        rho_mid = float(spearmanr(positions, mid_vals).statistic)
        rho_ons = float(spearmanr(positions, ons_vals).statistic)
        strict_mono = all(rms_vals[i] <= rms_vals[i + 1] + 0.15 for i in range(len(rms_vals) - 1))
        report["ladders"][lid] = {
            "num_total_stones": len(stones),
            "spearman_rms": round(rho_rms, 3),
            "spearman_mid": round(rho_mid, 3),
            "spearman_onset": round(rho_ons, 3),
            "total_lift_rms_db": round(rms_vals[-1] - rms_vals[0], 2),
            "monotonic_within_0_15db": strict_mono,
            "steps": step_rows,
        }
        print(
            f"\n=== {lid}: lift={rms_vals[-1] - rms_vals[0]:+.2f} dB | "
            f"Spearman rms={rho_rms:+.3f} mid={rho_mid:+.3f} ons={rho_ons:+.3f} | "
            f"mono={strict_mono} ==="
        )
        for r in step_rows:
            print(
                f"  pos={r['pos']:.2f} | rms={r['mean_rms_dbfs']:6.2f} | "
                f"mid={r['mean_mid_250_4k_db']:6.2f} | "
                f"ons={r['mean_onset_rate_hz']:.2f} Hz | k4={r['tokens_k4']}"
            )

    out_json = args.out_dir / "glide_order_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved glide-order report -> %s", out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
