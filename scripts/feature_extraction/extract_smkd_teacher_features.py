#!/usr/bin/env python
"""Extract a fresh, auditable CorrNet cache. Existing roots are never reused."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.corrnet_teacher import (
    OUTPUT_BRANCH,
    PREPROCESSING,
    CorrNetRunner,
    load_annotations,
    select_sample_ids,
)
from src.common.teacher_cache import (
    atomic_save_npy,
    atomic_write_json,
    build_manifest,
    create_fresh_cache,
    git_provenance,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract CorrNet features/logits into a brand-new cache root"
    )
    parser.add_argument("--output-root", required=True, help="Must not already exist")
    parser.add_argument(
        "--annotations",
        default=str(PROJECT_ROOT / "data" / "CSL" / "csl-daily.json"),
    )
    parser.add_argument(
        "--video-dir", default=str(PROJECT_ROOT / "data" / "CSL" / "video")
    )
    parser.add_argument(
        "--checkpoint",
        default=str(PROJECT_ROOT / "weights" / "teacher" / "smkd_csl_daily_real.pt"),
    )
    parser.add_argument("--subset", choices=("train", "dev", "test", "all"), required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Teacher checkpoint not found: {checkpoint}")
    annotations = load_annotations(args.annotations)
    sample_ids = select_sample_ids(annotations, args.subset, args.limit)
    video_dir = Path(args.video_dir).resolve()
    missing_videos = [sample_id for sample_id in sample_ids if not (video_dir / f"{sample_id}.mp4").is_file()]
    if missing_videos:
        raise FileNotFoundError(
            f"Missing {len(missing_videos)} selected videos; first: {missing_videos[0]}"
        )

    layout = create_fresh_cache(args.output_root)
    provenance = git_provenance(PROJECT_ROOT)
    manifest = build_manifest(
        checkpoint_path=checkpoint,
        code_commit=provenance["commit"],
        code_branch=provenance["branch"],
        code_dirty=provenance["dirty"],
        preprocessing=PREPROCESSING,
        output_branch=OUTPUT_BRANCH,
        subset=args.subset,
        sample_ids=sample_ids,
        command=sys.argv,
    )
    manifest["paths"] = {
        "features": "features",
        "logits": "logits",
        "annotations": str(Path(args.annotations).resolve()),
        "videos": str(video_dir),
    }
    atomic_write_json(layout["root"] / "manifest.json", manifest)

    print(f"Cache root: {layout['root']}")
    print(f"Checkpoint SHA256: {manifest['checkpoint']['sha256']}")
    print(
        f"Code: {manifest['code']['commit']} branch={manifest['code']['branch']} "
        f"dirty={manifest['code']['dirty']}"
    )
    print(f"Samples: {len(sample_ids)} ({args.subset})")
    runner = CorrNetRunner(
        project_root=PROJECT_ROOT,
        checkpoint_path=checkpoint,
        device=args.device,
    )
    samples: dict[str, dict[str, int | list[int]]] = {}
    for index, sample_id in enumerate(sample_ids, start=1):
        result = runner.infer_video(video_dir / f"{sample_id}.mp4")
        atomic_save_npy(layout["features"] / f"{sample_id}.npy", result["features"])
        atomic_save_npy(layout["logits"] / f"{sample_id}.npy", result["logits"])
        samples[sample_id] = {
            "frame_count": result["frame_count"],
            "feature_shape": list(result["features"].shape),
            "logit_shape": list(result["logits"].shape),
        }
        print(
            f"[{index}/{len(sample_ids)}] {sample_id}: frames={result['frame_count']} "
            f"teacher_steps={result['logits'].shape[0]}",
            flush=True,
        )

    manifest["status"] = "complete"
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["samples"] = samples
    atomic_write_json(layout["root"] / "manifest.json", manifest)
    print("Extraction complete; manifest status=complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
