"""
extract_skeleton_csl_daily.py
==============================
CSL-Daily 手部骨骼点提取 (Holistic + 时序插值)
输出: [T, V, C] numpy  (T=帧数, V=42, C=9)

Usage:
    #单条测试
    python scripts/feature_extraction/extract_skeleton_csl_daily.py single --video_path data/CSL/video/S000000_P0000_T00.mp4 --output_path processed/csl_daily/skeletons/S000000_P0000_T00_test.npy --inspect
    #全局运行
    python scripts/feature_extraction/extract_skeleton_csl_daily.py multi --video_path data/CSL/video/ --output_path processed/csl_daily/skeletons/ --inspect
"""

# ══════════════════════════════════════════════════
#  第一步：在 OS 层面永久重定向 fd=2 → /dev/null
#  C++ 的 write(2, ...) 全部丢弃
#  必须在 import mediapipe 之前执行
# ══════════════════════════════════════════════════
import os as _os
import sys as _sys

# 保存原始 stderr fd 的副本 (指向控制台)
_orig_stderr_fd = _os.dup(_sys.stderr.fileno())
_under_pytest = "pytest" in _sys.modules

# fd=2 → /dev/null，C++ 警告彻底消失
if not _under_pytest:
    _null_fd = _os.open(_os.devnull, _os.O_WRONLY)
    _os.dup2(_null_fd, _sys.stderr.fileno())
    _os.close(_null_fd)

# 用原始 fd 创建 Python 文件对象，供 logging 使用
_py_stderr = _sys.stderr if _under_pytest else open(
    _orig_stderr_fd, 'w', encoding='utf-8', closefd=False
)

# 注册异常钩子，确保 Python 报错能输出到原始 stderr，而不是被 /dev/null 吞掉
def _custom_excepthook(exctype, value, tb):
    import traceback
    traceback.print_exception(exctype, value, tb, file=_py_stderr)
_sys.excepthook = _custom_excepthook

_os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
_os.environ['GLOG_minloglevel'] = '3'
_os.environ["OMP_NUM_THREADS"] = "1"
_os.environ["MKL_NUM_THREADS"] = "1"
_os.environ["OPENBLAS_NUM_THREADS"] = "1"
_os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
_os.environ["NUMEXPR_NUM_THREADS"] = "1"

import warnings
warnings.filterwarnings("ignore")

# ══════ import 阶段：C++ 警告被 fd=2 重定向吞掉 ══════
import os, sys, json, argparse, logging, hashlib, subprocess, struct
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import mediapipe as mp
import mediapipe.python.solutions.holistic as mp_holistic
import mediapipe.python.solutions.hands as mp_hands
from tqdm import tqdm

# ══════ logging 使用原始 fd，正常输出到控制台 ══════
logging.basicConfig(stream=_py_stderr, level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)

# ─── 拓扑 ───
from src.common.skeleton_layouts import (
    HOLISTIC77_BODY_INDICES,
    HOLISTIC77_FACE_INDICES,
    HOLISTIC77_PART_SLICES,
    compute_bones,
    compute_motion,
    validate_extraction_layout,
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_frame_sha256(rgb_frame: np.ndarray) -> str:
    """Hash canonical frame payload: LE width/height followed by RGB row-major bytes."""
    frame = np.asarray(rgb_frame)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("canonical frame must be uint8 RGB [height,width,3]")
    height, width = frame.shape[:2]
    payload = struct.pack("<II", width, height) + np.ascontiguousarray(frame).tobytes()
    return hashlib.sha256(payload).hexdigest()


def source_video_timestamps_us(video_path: Path, *, expected_frames: int | None = None) -> List[int]:
    """Read each decoded frame's container best-effort PTS in microseconds."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
             "-show_entries", "frame=best_effort_timestamp_time,pkt_pts_time,pkt_dts_time",
             "-of", "json", str(Path(video_path))],
            capture_output=True, text=True, check=False,
        )
    except OSError as error:
        raise ValueError("ffprobe is required to read source presentation timestamps") from error
    if result.returncode != 0:
        raise ValueError(f"ffprobe failed for source video: {video_path}")
    try:
        frames = json.loads(result.stdout).get("frames", [])
    except (json.JSONDecodeError, AttributeError) as error:
        raise ValueError("ffprobe returned invalid frame timestamp JSON") from error
    timestamps: List[int] = []
    for index, frame in enumerate(frames):
        value = next((frame.get(name) for name in (
            "best_effort_timestamp_time", "pkt_pts_time", "pkt_dts_time"
        ) if frame.get(name) not in (None, "N/A")), None)
        if value is None:
            raise ValueError(f"source frame {index} has no presentation timestamp")
        try:
            timestamp = int(Decimal(str(value)) * Decimal(1_000_000))
        except (InvalidOperation, ValueError) as error:
            raise ValueError(f"source frame {index} has invalid presentation timestamp") from error
        if timestamp < 0 or (timestamps and timestamp <= timestamps[-1]):
            raise ValueError("video source presentation timestamps must be strictly increasing")
        timestamps.append(timestamp)
    if expected_frames is not None and len(timestamps) != expected_frames:
        raise ValueError(
            f"source video has {len(timestamps)} frames but feature has {expected_frames}"
        )
    return timestamps


def write_timestamp_sidecar(
    output_path: Path, video_path: Path, timestamps_us: List[int]
) -> Path:
    output_path = Path(output_path)
    payload = {
        "schema_version": 1,
        "source_video": str(Path(video_path).resolve()),
        "source_video_sha256": _file_sha256(Path(video_path)),
        "frame_count": len(timestamps_us),
        "timestamp_unit": "us",
        "timestamp_precision": "ffprobe best_effort/source frame PTS microseconds",
        "timestamps_us": [int(value) for value in timestamps_us],
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output_path


def canonical_l0_from_video(
    video_path: Path,
    *,
    orientation: str = "decoded_rotation_applied",
    crop: str = "full_frame",
    mirror: bool = False,
) -> tuple[List[dict], dict]:
    """Decode source frames and derive L0 bytes/PTS without caller-supplied hashes."""
    video = Path(video_path)
    if not video.is_file():
        raise ValueError(f"source video does not exist: {video}")
    timestamps = source_video_timestamps_us(video)
    cap = cv2.VideoCapture(str(video))
    frames: List[dict] = []
    try:
        index = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if index >= len(timestamps):
                raise ValueError("decoded frame count exceeds ffprobe PTS count")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if mirror:
                rgb = cv2.flip(rgb, 1)
            frames.append({
                "timestamp_us": int(timestamps[index]),
                "sha256": canonical_frame_sha256(rgb),
            })
            index += 1
    finally:
        cap.release()
    if len(frames) != len(timestamps):
        raise ValueError("decoded frame count does not match ffprobe PTS count")
    if not frames:
        raise ValueError("source video contains no decodable frames")
    height, width = rgb.shape[:2]
    return frames, {
        "orientation": orientation, "crop": crop, "mirror": mirror,
        "rgb_byte_order": "R,G,B", "dimensions": {"width": width, "height": height},
        "row_major": True, "source_video": str(video.resolve()),
        "source_video_sha256": _file_sha256(video),
        "timestamp_unit": "us",
        "timestamp_precision": "ffprobe best_effort/source frame PTS microseconds",
    }


def rebuild_timestamp_sidecar(
    feature_path: Path, video_path: Path, output_path: Path | None = None
) -> Path:
    features = np.load(Path(feature_path), allow_pickle=False)
    if features.ndim < 1 or features.shape[0] <= 0:
        raise ValueError("feature file must contain at least one frame")
    timestamps = source_video_timestamps_us(video_path, expected_frames=int(features.shape[0]))
    destination = output_path or Path(feature_path).with_suffix(".timestamps.json")
    return write_timestamp_sidecar(destination, video_path, timestamps)


def _suppress_cpp_warnings():
    """在子进程中重定向 fd=2，消除 C++ 警告。"""
    import os as __os, sys as __sys
    try:
        __null = __os.open(__os.devnull, __os.O_WRONLY)
        __os.dup2(__null, __sys.stderr.fileno())
        __os.close(__null)
    except Exception:
        pass


class SkeletonExtractor:
    def __init__(self, method="holistic",
                 min_detection_confidence=0.5, min_tracking_confidence=0.5,
                 interpolate=True, interpolate_max_gap=999,
                 min_valid_frames_ratio=0.05,
                 center_on_wrist=False,
                 skeleton_layout="hand42"):
        validate_extraction_layout(method, skeleton_layout)
        self.method = method
        self.skeleton_layout = skeleton_layout
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.interpolate = interpolate
        self.interpolate_max_gap = interpolate_max_gap
        self.min_valid_frames_ratio = min_valid_frames_ratio
        self.center_on_wrist = center_on_wrist
        self.source_timestamps_us: List[int] = []

    def extract(self, video_path: str) -> Optional[np.ndarray]:
        if self.method == "holistic":
            joints = self._extract_holistic(video_path)
        else:
            joints = self._extract_full_frame(video_path)

        if joints is None or len(joints) == 0:
            return None
        self.source_timestamps_us = source_video_timestamps_us(
            Path(video_path), expected_frames=len(joints)
        )

        j = joints[:, :, :3]
        if self.skeleton_layout == "holistic77":
            hand_points = np.concatenate(
                [
                    j[:, HOLISTIC77_PART_SLICES["left_hand"], :],
                    j[:, HOLISTIC77_PART_SLICES["right_hand"], :],
                ],
                axis=1,
            )
            any_hand = np.any(hand_points != 0, axis=(1, 2))
        else:
            any_hand = np.any(j != 0, axis=(1, 2))
        if any_hand.mean() < self.min_valid_frames_ratio:
            return None

        if self.interpolate:
            joints = self._interpolate_gaps(joints, self.interpolate_max_gap)

        if self.center_on_wrist:
            if self.skeleton_layout == "holistic77":
                joints[:, 9:30, :] -= joints[:, 9:10, :]
                joints[:, 30:51, :] -= joints[:, 30:31, :]
            else:
                joints[:, :21, :] -= joints[:, 0:1, :]
                joints[:, 21:42, :] -= joints[:, 21:22, :]

        bones  = self._compute_bones(joints)
        motion = self._compute_motion(joints)
        return np.concatenate([joints, bones, motion], axis=-1)

    def _extract_holistic(self, video_path: str) -> Optional[np.ndarray]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        joints_list: List[np.ndarray] = []
        try:
            with mp_holistic.Holistic(
                static_image_mode=False, model_complexity=1,
                smooth_landmarks=True, enable_segmentation=False,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            ) as holistic:
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    # Resize to speed up without losing relative accuracy
                    h, w = frame.shape[:2]
                    max_dim = 480
                    if max(h, w) > max_dim:
                        scale = max_dim / max(h, w)
                        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                    r = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    left  = np.zeros((21, 3), dtype=np.float32)
                    right = np.zeros((21, 3), dtype=np.float32)
                    if r.left_hand_landmarks:
                        left = np.array([[l.x, l.y, l.z] for l in r.left_hand_landmarks.landmark], dtype=np.float32)
                    if r.right_hand_landmarks:
                        right = np.array([[l.x, l.y, l.z] for l in r.right_hand_landmarks.landmark], dtype=np.float32)
                    if self.skeleton_layout == "holistic77":
                        body = np.zeros((9, 3), dtype=np.float32)
                        face = np.zeros((26, 3), dtype=np.float32)
                        if r.pose_landmarks:
                            landmarks = r.pose_landmarks.landmark
                            body = np.array(
                                [
                                    [landmarks[i].x, landmarks[i].y, landmarks[i].z]
                                    for i in HOLISTIC77_BODY_INDICES
                                ],
                                dtype=np.float32,
                            )
                        if r.face_landmarks:
                            landmarks = r.face_landmarks.landmark
                            face = np.array(
                                [
                                    [landmarks[i].x, landmarks[i].y, landmarks[i].z]
                                    for i in HOLISTIC77_FACE_INDICES
                                ],
                                dtype=np.float32,
                            )
                        joints_list.append(
                            np.concatenate([body, left, right, face], axis=0)
                        )
                    else:
                        joints_list.append(np.concatenate([left, right], axis=0))
        finally:
            cap.release()
        if not joints_list:
            return None
        return np.stack(joints_list, axis=0).astype(np.float32)

    def _extract_full_frame(self, video_path: str) -> Optional[np.ndarray]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        joints_list: List[np.ndarray] = []
        try:
            with mp_hands.Hands(
                static_image_mode=False, max_num_hands=2,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            ) as hands:
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    # Resize to speed up without losing relative accuracy
                    h, w = frame.shape[:2]
                    max_dim = 480
                    if max(h, w) > max_dim:
                        scale = max_dim / max(h, w)
                        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                    r = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    left, right = self._parse_hands_results(r)
                    joints_list.append(np.concatenate([left, right], axis=0))
        finally:
            cap.release()
        if not joints_list:
            return None
        return np.stack(joints_list, axis=0).astype(np.float32)

    @staticmethod
    def _parse_hands_results(results):
        left, right = np.zeros((21,3),np.float32), np.zeros((21,3),np.float32)
        if not (results.multi_hand_landmarks and results.multi_handedness):
            return left, right
        landmarks_list = []
        labels = []
        for hlm, hd in zip(results.multi_hand_landmarks, results.multi_handedness):
            arr = np.array([[l.x, l.y, l.z] for l in hlm.landmark], dtype=np.float32)
            label = hd.classification[0].label
            landmarks_list.append(arr)
            labels.append(label)
        
        # Conflict resolution if both hands are detected but classified with same label
        if len(landmarks_list) == 2 and labels[0] == labels[1]:
            x0 = landmarks_list[0][:, 0].mean()
            x1 = landmarks_list[1][:, 0].mean()
            # Smaller x coordinate is Right hand, larger x is Left hand (facing camera view)
            if x0 < x1:
                right, left = landmarks_list[0], landmarks_list[1]
            else:
                left, right = landmarks_list[0], landmarks_list[1]
        else:
            for arr, label in zip(landmarks_list, labels):
                if label == "Left":
                    left = arr
                else:
                    right = arr
        return left, right

    def _interpolate_gaps(self, joints: np.ndarray, max_gap: int = 999) -> np.ndarray:
        result = joints.copy()
        part_slices = (
            tuple(HOLISTIC77_PART_SLICES.values())
            if self.skeleton_layout == "holistic77"
            else (slice(0, 21), slice(21, 42))
        )
        for part_slice in part_slices:
            # Check if any coordinate of the hand's 21 landmarks is non-zero (more robust than checking wrist only)
            nz = np.where(
                np.any(result[:, part_slice, :] != 0, axis=(1, 2))
            )[0]
            if len(nz) == 0:
                continue
            first, last = nz[0], nz[-1]
            # 首尾扩展
            if first > 0:
                result[:first, part_slice, :] = result[first, part_slice, :]
            if last < result.shape[0] - 1:
                result[last + 1:, part_slice, :] = result[last, part_slice, :]
            # 中间插值
            for i in range(len(nz) - 1):
                s, e = nz[i], nz[i+1]
                gap = e - s - 1
                if gap == 0 or gap > max_gap:
                    continue
                for idx in range(part_slice.start, part_slice.stop):
                    for c in range(3):
                        sv, ev = result[s, idx, c], result[e, idx, c]
                        for t in range(s+1, e):
                            result[t, idx, c] = sv + (ev - sv) * (t - s) / (e - s)
        return result

    def _compute_bones(self, joints):
        return compute_bones(joints, self.skeleton_layout)

    @staticmethod
    def _compute_motion(joints):
        return compute_motion(joints)


def _proc_wrapper(args):
    return BatchSkeletonProcessor._proc(*args)


class BatchSkeletonProcessor:
    def __init__(self, video_mapping, output_dir, checkpoint_path, workers=4, **kw):
        self.video_mapping = video_mapping
        self.output_dir = Path(output_dir)
        self.checkpoint_path = Path(checkpoint_path)
        self.workers = workers
        self.ext_params = kw
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoint = self._load()

    def _load(self):
        if self.checkpoint_path.exists():
            with open(self.checkpoint_path) as f:
                ckpt = json.load(f)
            logger.info(f"断点: 完成 {len(ckpt.get('completed',{}))} / 失败 {len(ckpt.get('failed',{}))}")
            return ckpt
        return {"completed": {}, "failed": {}}

    def _save(self):
        with open(self.checkpoint_path, "w") as f:
            json.dump(self.checkpoint, f, ensure_ascii=False, indent=2)

    def _done(self, vid):
        if vid in self.checkpoint["completed"]:
            if (
                (self.output_dir / f"{vid}.npy").exists()
                and (self.output_dir / f"{vid}.timestamps.json").exists()
            ):
                return True
            del self.checkpoint["completed"][vid]
        return False

    @staticmethod
    def _proc(vid, path, odir, params):
        _suppress_cpp_warnings()
        try:
            ext = SkeletonExtractor(**params)
            data = ext.extract(path)
            if data is None:
                return vid, False, None, "None"
            np.save(str(Path(odir) / f"{vid}.npy"), data)
            write_timestamp_sidecar(
                Path(odir) / f"{vid}.timestamps.json",
                Path(path),
                ext.source_timestamps_us,
            )
            return vid, True, data.shape[0], "ok"
        except Exception as e:
            return vid, False, None, str(e)

    def run(self):
        pending = {v: i for v, i in self.video_mapping.items() if not self._done(v)}
        total = len(self.video_mapping)
        done = total - len(pending)
        logger.info(f"总计 {total}，已完成 {done}，待处理 {len(pending)}")
        if not pending:
            return
        ok = fail = 0
        import multiprocessing
        tasks = [(v, i["path"], str(self.output_dir), self.ext_params) for v, i in pending.items()]
        with multiprocessing.Pool(processes=self.workers, maxtasksperchild=100) as pool:
            with tqdm(total=len(pending), desc="Extracting", file=_py_stderr) as pbar:
                for vid, s, n, m in pool.imap_unordered(_proc_wrapper, tasks):
                    if s:
                        self.checkpoint["completed"][vid] = {"frames": n}
                        ok += 1
                    else:
                        self.checkpoint["failed"][vid] = m
                        fail += 1
                        logger.warning(f"失败 {vid}: {m}")
                    if (ok + fail) % 50 == 0:
                        self._save()
                    pbar.update(1)
                    pbar.set_postfix(ok=ok, fail=fail)
        self._save()
        logger.info(f"完毕: ok={ok} fail={fail} 累计={len(self.checkpoint['completed'])}/{total}")
        if self.checkpoint["failed"]:
            fl = self.checkpoint_path.with_name("extraction_failures.txt")
            with open(fl, "w") as f:
                for v, m in self.checkpoint["failed"].items():
                    f.write(f"{v}\t{m}\n")


def load_video_mapping(p):
    with open(p, encoding="utf-8") as f:
        m = json.load(f)
    logger.info(f"映射: {len(m)} 条")
    return m


def scan_video_directory(video_dir):
    video_dir = Path(video_dir)
    if not video_dir.is_dir():
        raise FileNotFoundError(f"Video directory not found: {video_dir}")
    extensions = {".mp4", ".avi", ".mov", ".mkv"}
    mapping = {
        path.stem: {"path": str(path.resolve())}
        for path in sorted(video_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in extensions
    }
    if not mapping:
        raise ValueError(f"No video files found under: {video_dir}")
    logger.info(f"Scanned {len(mapping)} videos from {video_dir}")
    return mapping


def inspect_npy(p):
    d = np.load(p)
    T, V, C = d.shape
    j = d[:, :, :3]
    if V == 77:
        _py_stderr.write(f"{p}\n")
        _py_stderr.write(f"  shape={d.shape}  dtype={d.dtype}\n")
        for name, part_slice in HOLISTIC77_PART_SLICES.items():
            valid = np.any(j[:, part_slice, :] != 0, axis=(1, 2))
            _py_stderr.write(
                f"  {name}: {valid.sum()}/{T} ({valid.mean():.0%})\n"
            )
        _py_stderr.flush()
        return
    if V != 42:
        raise ValueError(f"Unsupported skeleton point count: {V}")
    l = np.any(j[:, :21, :] != 0, axis=(1, 2))
    r = np.any(j[:, 21:, :] != 0, axis=(1, 2))
    _py_stderr.write(f"{p}\n")
    _py_stderr.write(f"  shape={d.shape}  dtype={d.dtype}\n")
    _py_stderr.write(f"  左手帧: {l.sum()}/{T} ({l.mean():.0%})  "
                     f"右手帧: {r.sum()}/{T} ({r.mean():.0%})  "
                     f"至少一手: {(l|r).sum()}/{T} ({(l|r).mean():.0%})\n")
    _py_stderr.flush()


def main():
    pa = argparse.ArgumentParser()
    sub = pa.add_subparsers(dest="mode")

    p1 = sub.add_parser("single")
    p1.add_argument("--video_path", required=True)
    p1.add_argument("--output_path", required=True)
    p1.add_argument("--method", default="holistic", choices=["holistic", "full_frame"])
    p1.add_argument(
        "--skeleton_layout",
        default="hand42",
        choices=["hand42", "holistic77"],
    )
    p1.add_argument("--no_interpolate", action="store_true")
    p1.add_argument("--inspect", action="store_true")

    p2 = sub.add_parser("batch")
    video_source = p2.add_mutually_exclusive_group(required=True)
    video_source.add_argument("--video_mapping")
    video_source.add_argument("--video_dir")
    p2.add_argument("--output_dir", default="processed/csl_daily/skeletons")
    p2.add_argument("--checkpoint_dir", default="processed/csl_daily/checkpoints")
    p2.add_argument("--workers", type=int, default=4)
    p2.add_argument("--method", default="holistic", choices=["holistic", "full_frame"])
    p2.add_argument(
        "--skeleton_layout",
        default="hand42",
        choices=["hand42", "holistic77"],
    )
    p2.add_argument("--no_interpolate", action="store_true")

    p3 = sub.add_parser("inspect")
    p3.add_argument("npy_path")

    args = pa.parse_args()

    if args.mode == "single":
        ext = SkeletonExtractor(
            method=args.method,
            interpolate=not args.no_interpolate,
            skeleton_layout=args.skeleton_layout,
        )
        data = ext.extract(args.video_path)
        if data is None:
            logger.error("提取失败"); sys.exit(1)
        out = Path(args.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(out), data)
        write_timestamp_sidecar(
            out.with_suffix(".timestamps.json"),
            Path(args.video_path),
            ext.source_timestamps_us,
        )
        logger.info(f"已保存: {out}  shape={data.shape}")
        if args.inspect:
            inspect_npy(str(out))

    elif args.mode == "batch":
        m = (
            load_video_mapping(args.video_mapping)
            if args.video_mapping
            else scan_video_directory(args.video_dir)
        )
        ckpt = (
            Path(args.checkpoint_dir)
            / f"skeleton_{args.skeleton_layout}_checkpoint.json"
        )
        BatchSkeletonProcessor(
            m, args.output_dir, str(ckpt), workers=args.workers,
            method=args.method,
            interpolate=not args.no_interpolate,
            skeleton_layout=args.skeleton_layout,
        ).run()

    elif args.mode == "inspect":
        inspect_npy(args.npy_path)

    else:
        pa.print_help()


if __name__ == "__main__":
    main()
