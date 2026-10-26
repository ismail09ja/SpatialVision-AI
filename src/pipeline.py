"""SpatialVision AI end-to-end processing pipeline orchestrator."""

import os
import time
from typing import Dict, Any, Optional, Callable
import numpy as np

from src.ingest.video_loader import VideoSampler, CameraIntrinsics
from src.depth.metric_estimator import MetricDepthEstimator
from src.reconstruction.point_cloud import PointCloudReconstructor, CameraPose
from src.geometry.planar_segmentation import PlanarSurfaceSegmenter, SurfacePlane
from src.geometry.scale_calibrator import MetricScaleCalibrator
from src.export.spatial_manifest import SpatialManifestExporter
from src.reconstruction.texture_baker import TextureBaker


class SpatialVisionPipeline:
    """Master pipeline executing the full 3D spatial reconstruction and metric area calculation."""

    def __init__(
        self,
        target_keyframes: int = 24,
        blur_threshold: float = 60.0,
        voxel_size_m: float = 0.04,
        distance_threshold_m: float = 0.06,
        nominal_cam_height_m: float = 1.5,
    ):
        self.sampler = VideoSampler(
            blur_threshold=blur_threshold,
            target_keyframes=target_keyframes,
        )
        self.depth_estimator = MetricDepthEstimator(
            nominal_cam_height_m=nominal_cam_height_m
        )
        self.reconstructor = PointCloudReconstructor(
            voxel_size_m=voxel_size_m
        )
        self.segmenter = PlanarSurfaceSegmenter(
            distance_threshold=distance_threshold_m
        )
        self.calibrator = MetricScaleCalibrator()
        self.baker = TextureBaker()

    def run(
        self,
        video_path: str,
        scale_calibration_factor: float = 1.0,
        scene_mode: str = "auto",
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> Dict[str, Any]:
        """Execute the end-to-end pipeline on input monocular video.

        Args:
            video_path: Path to .mp4 or .mov video file
            scale_calibration_factor: User manual metric scale factor (default 1.0)
            scene_mode: 'auto', 'wall' (single wall), or 'room' (walkthrough)
            progress_callback: Optional callback(stage_name, fraction_0_to_1)

        Returns:
            Dictionary containing points, colors, planes, manifest, and runtime stats.
        """
        start_time = time.time()

        def _update(stage: str, frac: float):
            if progress_callback:
                progress_callback(stage, frac)

        # 1. Ingestion & Keyframe Selection
        _update("Extracting and filtering video keyframes...", 0.15)
        keyframes, timestamps, intrinsics, video_meta = self.sampler.extract_keyframes(video_path)

        # 2. Metric Depth & Normal Estimation
        _update("Estimating metric depth and surface normal vectors...", 0.35)
        depth_maps = []
        normal_maps = []
        for frame in keyframes:
            try:
                d_map = self.depth_estimator.estimate_metric_depth(
                    frame, intrinsics, scale_factor=scale_calibration_factor, scene_mode=scene_mode
                )
            except TypeError:
                d_map = self.depth_estimator.estimate_metric_depth(
                    frame, intrinsics, scale_factor=scale_calibration_factor
                )
            n_map = self.depth_estimator.compute_surface_normals(d_map, intrinsics)
            depth_maps.append(d_map)
            normal_maps.append(n_map)

        # 3. Camera Tracking & 3D Point Cloud Fusion
        _update("Estimating camera trajectory and fusing 3D voxel grid...", 0.60)
        poses = self.reconstructor.estimate_camera_trajectory(keyframes, intrinsics)
        fused_data = self.reconstructor.fuse_frames(
            keyframes, depth_maps, normal_maps, intrinsics, poses
        )

        pts = fused_data["points"]
        cols = fused_data["colors"]

        # 4. Planar Segmentation & Area Computation
        _update("Segmenting architectural surfaces and calculating metric areas...", 0.85)
        planes, remaining_pts = self.segmenter.segment_surfaces(pts, cols)

        # 5. Scale Calibration
        self.calibrator.scale_factor = scale_calibration_factor
        if abs(scale_calibration_factor - 1.0) > 1e-4:
            pts = self.calibrator.apply_scale_to_points(pts)
            planes = self.calibrator.apply_scale_to_planes(planes)

        # 6. Photorealistic Texture Baking
        _update("Baking photorealistic surface textures from keyframes...", 0.90)
        base_dir = os.path.dirname(os.path.abspath(video_path))
        texture_dir = os.path.join(base_dir, "output", "textures")
        for plane in planes:
            tex_filename = f"texture_plane_{plane.plane_id}.jpg"
            tex_path = os.path.join(texture_dir, tex_filename)
            self.baker.bake_plane_texture(plane, keyframes, poses, intrinsics, tex_path)

        # 7. Final Manifest Compilation
        _update("Compiling spatial intelligence manifest...", 0.95)
        manifest = SpatialManifestExporter.generate_manifest_dict(
            planes, video_meta, scale_factor=self.calibrator.scale_factor
        )

        total_time = round(time.time() - start_time, 2)
        manifest["summary_metrics"]["processing_time_seconds"] = total_time

        _update("Reconstruction complete!", 1.0)

        return {
            "points": pts,
            "colors": cols,
            "planes": planes,
            "poses": poses,
            "keyframes": keyframes,
            "intrinsics": intrinsics,
            "manifest": manifest,
            "processing_time_sec": total_time,
        }
