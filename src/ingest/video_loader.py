"""Video ingestion, blur filtering, and camera intrinsics estimation module."""

import os
from typing import List, Tuple, Dict, Any, Optional
import cv2
import numpy as np


class CameraIntrinsics:
    """Camera intrinsic parameters for pinhole camera model."""

    def __init__(
        self,
        width: int,
        height: int,
        fx: Optional[float] = None,
        fy: Optional[float] = None,
        cx: Optional[float] = None,
        cy: Optional[float] = None,
        hfov_deg: float = 68.0,
    ):
        self.width = width
        self.height = height

        # If focal length is not provided, estimate from default smartphone FOV along longest sensor axis
        if fx is None or fy is None:
            hfov_rad = np.radians(hfov_deg)
            ref_dim = float(max(width, height))
            self.fx = (ref_dim / 2.0) / np.tan(hfov_rad / 2.0)
            self.fy = self.fx  # Assume square pixels
        else:
            self.fx = float(fx)
            self.fy = float(fy)

        self.cx = width / 2.0 if cx is None else float(cx)
        self.cy = height / 2.0 if cy is None else float(cy)

    @property
    def matrix(self) -> np.ndarray:
        """Return 3x3 intrinsic calibration matrix K."""
        return np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)

    def to_dict(self) -> Dict[str, float]:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
        }


class VideoSampler:
    """Extracts, filters and selects keyframes from monocular walkthrough video."""

    def __init__(
        self,
        blur_threshold: float = 80.0,
        min_frame_interval: int = 5,
        target_keyframes: int = 40,
        max_dimension: int = 960,
    ):
        self.blur_threshold = blur_threshold
        self.min_frame_interval = min_frame_interval
        self.target_keyframes = target_keyframes
        self.max_dimension = max_dimension

    @staticmethod
    def compute_blur_score(frame_bgr: np.ndarray) -> float:
        """Compute blur score using variance of Laplacian. Higher is sharper."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return float(laplacian.var())

    def resize_preserving_aspect(self, image: np.ndarray) -> np.ndarray:
        """Resize image so its longest dimension does not exceed max_dimension."""
        h, w = image.shape[:2]
        if max(h, w) <= self.max_dimension:
            return image
        scale = self.max_dimension / float(max(h, w))
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def extract_keyframes(
        self, video_path: str
    ) -> Tuple[List[np.ndarray], List[float], CameraIntrinsics, Dict[str, Any]]:
        """Extract high-quality keyframes from video.

        Returns:
            keyframes: List of RGB images (resized)
            timestamps: List of frame timestamps in seconds
            intrinsics: Estimated CameraIntrinsics
            metadata: Video metadata summary
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found at {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file {video_path}")

        if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        meta_rot = int(cap.get(cv2.CAP_PROP_ORIENTATION_META)) if hasattr(cv2, "CAP_PROP_ORIENTATION_META") else 0

        candidate_frames = []
        timestamps = []
        blur_scores = []

        frame_idx = 0
        step = max(1, total_frames // (self.target_keyframes * 3))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step == 0:
                # Fallback rotation if OpenCV headless did not apply orientation metadata
                if meta_rot in (90, 270) and frame.shape[1] > frame.shape[0]:
                    rot_code = cv2.ROTATE_90_CLOCKWISE if meta_rot == 90 else cv2.ROTATE_90_COUNTERCLOCKWISE
                    frame = cv2.rotate(frame, rot_code)
                elif meta_rot == 180 and orig_w == frame.shape[1] and orig_h == frame.shape[0]:
                    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO") and cap.get(cv2.CAP_PROP_ORIENTATION_AUTO) == 0:
                        frame = cv2.rotate(frame, cv2.ROTATE_180)
                resized = self.resize_preserving_aspect(frame)
                score = self.compute_blur_score(resized)
                candidate_frames.append(resized)
                timestamps.append(frame_idx / fps)
                blur_scores.append(score)

            frame_idx += 1

        cap.release()

        if not candidate_frames:
            raise ValueError("No valid frames could be decoded from the video.")

        # Filter out blurry frames
        median_blur = float(np.median(blur_scores)) if blur_scores else 100.0
        effective_thresh = min(self.blur_threshold, median_blur * 0.6)

        selected_frames = []
        selected_timestamps = []

        last_selected_rgb = None
        for i, (frm, ts, score) in enumerate(zip(candidate_frames, timestamps, blur_scores)):
            if score < effective_thresh and len(candidate_frames) > 10:
                continue

            # Check visual diversity with previous selected frame
            rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
            if last_selected_rgb is not None:
                diff = np.mean(np.abs(rgb.astype(np.float32) - last_selected_rgb.astype(np.float32)))
                if diff < 6.0:  # Redundant static frame
                    continue

            selected_frames.append(rgb)
            selected_timestamps.append(ts)
            last_selected_rgb = rgb

            if len(selected_frames) >= self.target_keyframes:
                break

        # Fallback if too aggressive filtering
        if len(selected_frames) < 3:
            selected_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in candidate_frames[:self.target_keyframes]]
            selected_timestamps = timestamps[:self.target_keyframes]

        h, w = selected_frames[0].shape[:2]
        intrinsics = CameraIntrinsics(width=w, height=h)

        metadata = {
            "original_width": orig_w,
            "original_height": orig_h,
            "processed_width": w,
            "processed_height": h,
            "fps": fps,
            "total_video_frames": total_frames,
            "extracted_keyframes_count": len(selected_frames),
            "median_blur_score": median_blur,
        }

        return selected_frames, selected_timestamps, intrinsics, metadata
