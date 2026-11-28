import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from mmpose.apis import inference_topdown, init_model
from mmpose.utils import register_all_modules


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def convert_to_mska(keypoints, width, height):
    keypoints = keypoints.astype(np.float32, copy=True)
    xy = keypoints[..., :2]
    scores = keypoints[..., 2]

    invalid = (
        ~np.isfinite(xy).all(axis=-1)
        | (xy[..., 0] < 0)
        | (xy[..., 0] >= width)
        | (xy[..., 1] < 0)
        | (xy[..., 1] >= height)
    )

    frame_indices = np.arange(len(keypoints))

    for joint in range(133):
        valid = ~invalid[:, joint]

        if valid.any():
            for coordinate in range(2):
                xy[~valid, joint, coordinate] = np.interp(
                    frame_indices[~valid],
                    frame_indices[valid],
                    xy[valid, joint, coordinate],
                )
        else:
            xy[:, joint, 0] = width * 0.5
            xy[:, joint, 1] = height * 0.5

    xy[..., 0] = np.clip(xy[..., 0], 0, width - 1)
    xy[..., 1] = np.clip(xy[..., 1], 0, height - 1)

    xy[..., 0] *= 512.0 / width
    xy[..., 1] *= 512.0 / height

    scores[:] = np.clip(
        np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0),
        0.0,
        1.0,
    )

    return keypoints, int(invalid.sum())


def valid_cache(path):
    try:
        array = np.load(path, mmap_mode="r")
        return (
            array.ndim == 3
            and array.shape[1:] == (133, 3)
            and array.dtype == np.float32
            and array.shape[0] > 0
        )
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--id-list", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument(
        "--subset",
        choices=("all", "train", "dev", "test"),
        default="all",
    )
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    sample_ids = [
        line.strip()
        for line in args.id_list.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]

    if args.limit is not None:
        sample_ids = sample_ids[:args.limit]

    output_dir = args.output_root / "keypoints"
    output_dir.mkdir(parents=True, exist_ok=True)

    error_path = args.output_root / "errors.log"
    error_path.write_text("", encoding="utf-8")

    register_all_modules()
    model = init_model(
        str(args.config),
        str(args.checkpoint),
        device=args.device,
    )

    completed = []
    failures = []
    start_time = time.time()

    for position, sample_id in enumerate(sample_ids, start=1):
        video_path = args.video_dir / f"{sample_id}.mp4"
        output_path = output_dir / f"{sample_id}.npy"

        if output_path.exists() and valid_cache(output_path):
            completed.append(sample_id)
            print(f"[{position}/{len(sample_ids)}] cached {sample_id}")
            continue

        try:
            capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                raise RuntimeError(f"cannot open video: {video_path}")

            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            expected_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

            frames = []

            with torch.inference_mode():
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break

                    result = inference_topdown(model, frame)

                    if len(result) != 1:
                        raise RuntimeError(
                            f"expected one pose result, got {len(result)}"
                        )

                    prediction = result[0].pred_instances
                    xy = np.asarray(
                        prediction.keypoints[0],
                        dtype=np.float32,
                    )
                    scores = np.asarray(
                        prediction.keypoint_scores[0],
                        dtype=np.float32,
                    )

                    if xy.shape != (133, 2):
                        raise RuntimeError(
                            f"unexpected keypoint shape: {xy.shape}"
                        )

                    frames.append(
                        np.concatenate(
                            [xy, scores[:, None]],
                            axis=1,
                        )
                    )

            capture.release()

            if not frames:
                raise RuntimeError("decoded zero frames")

            keypoints = np.stack(frames).astype(np.float32)

            if expected_frames > 0 and len(keypoints) != expected_frames:
                raise RuntimeError(
                    f"frame mismatch: decoded={len(keypoints)}, "
                    f"expected={expected_frames}"
                )

            keypoints, repaired = convert_to_mska(
                keypoints,
                width,
                height,
            )

            temporary_path = output_path.with_suffix(".tmp.npy")
            np.save(temporary_path, keypoints)
            temporary_path.replace(output_path)

            completed.append(sample_id)

            if position % args.log_every == 0:
                elapsed = time.time() - start_time
                rate = position / max(elapsed, 1e-6)
                remaining = (len(sample_ids) - position) / max(rate, 1e-6)

                print(
                    f"[{position}/{len(sample_ids)}] {sample_id}: "
                    f"shape={keypoints.shape}, repaired={repaired}, "
                    f"elapsed={elapsed / 3600:.2f}h, "
                    f"eta={remaining / 3600:.2f}h"
                )

        except Exception as error:
            try:
                capture.release()
            except Exception:
                pass

            message = f"{sample_id}: {type(error).__name__}: {error}"
            failures.append(message)

            with error_path.open("a", encoding="utf-8") as stream:
                stream.write(message + "\n")

            print(f"[{position}/{len(sample_ids)}] ERROR {message}")

    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "subset": args.subset,
        "input_source": "mp4-derived-csl-daily-video",
        "coordinate_space": [512, 512],
        "keypoint_layout": "coco-wholebody-133",
        "tensor_contract": "[T,133,3]-float32",
        "sample_count_expected": len(sample_ids),
        "sample_count_completed": len(completed),
        "failure_count": len(failures),
        "config": str(args.config),
        "config_sha256": file_sha256(args.config),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "samples": completed,
        "failures": failures,
    }

    manifest_path = args.output_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps({
        "completed": len(completed),
        "failed": len(failures),
        "manifest": str(manifest_path),
    }, ensure_ascii=False, indent=2))

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
