"""Point cloud backprojection, multi-view pose estimation, and 3D fusion."""

from typing import List, Tuple, Optional, Dict, Any
import cv2
import numpy as np
import trimesh
from src.ingest.video_loader import CameraIntrinsics


class CameraPose:
    """Rigid 3D camera pose: Rotation (3x3) and Translation (3x1)."""

    def __init__(self, R: Optional[np.ndarray] = None, t: Optional[np.ndarray] = None):
        self.R = np.eye(3, dtype=np.float64) if R is None else R.astype(np.float64)
        self.t = np.zeros((3, 1), dtype=np.float64) if t is None else t.astype(np.float64).reshape(3, 1)

    @property
    def matrix4x4(self) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.R
        T[:3, 3:] = self.t
        return T

    def transform_points(self, points_3d: np.ndarray) -> np.ndarray:
        """Transform (N, 3) points from camera frame to world frame: P_world = R * P_cam + t."""
        if len(points_3d) == 0:
            return points_3d
        return (self.R @ points_3d.T).T + self.t.T


class PointCloudReconstructor:
    """Fuses multi-view RGB-D frames into a unified metric 3D point cloud and mesh."""

    def __init__(
        self,
        voxel_size_m: float = 0.05,  # 5cm voxel grid downsampling
        outlier_std_ratio: float = 2.0,
        subsample_step: int = 6,      # Subsample pixel grid for efficiency
    ):
        self.voxel_size = voxel_size_m
        self.outlier_std_ratio = outlier_std_ratio
        self.subsample_step = subsample_step

    def estimate_camera_trajectory(
        self,
        frames_rgb: List[np.ndarray],
        intrinsics: CameraIntrinsics,
    ) -> List[CameraPose]:
        """Estimate trajectory [R_i, t_i] for each keyframe relative to frame 0."""
        n_frames = len(frames_rgb)
        poses = [CameraPose()]  # First frame is origin

        if n_frames < 2:
            return poses

        orb = cv2.ORB_create(nfeatures=1500)
        k_matrix = intrinsics.matrix

        curr_R = np.eye(3, dtype=np.float64)
        curr_t = np.zeros((3, 1), dtype=np.float64)

        for i in range(1, n_frames):
            prev_gray = cv2.cvtColor(frames_rgb[i - 1], cv2.COLOR_RGB2GRAY)
            curr_gray = cv2.cvtColor(frames_rgb[i], cv2.COLOR_RGB2GRAY)

            # Detect keypoints and compute descriptors
            kp1, des1 = orb.detectAndCompute(prev_gray, None)
            kp2, des2 = orb.detectAndCompute(curr_gray, None)

            if des1 is not None and des2 is not None and len(kp1) >= 8 and len(kp2) >= 8:
                bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
                matches = bf.match(des1, des2)
                matches = sorted(matches, key=lambda x: x.distance)

                if len(matches) >= 8:
                    pts1 = np.ascontiguousarray(
                        [kp1[m.queryIdx].pt for m in matches[:100]], dtype=np.float64
                    ).reshape(-1, 2)
                    pts2 = np.ascontiguousarray(
                        [kp2[m.trainIdx].pt for m in matches[:100]], dtype=np.float64
                    ).reshape(-1, 2)
                    k_mat = np.ascontiguousarray(k_matrix, dtype=np.float64)

                    valid_inputs = (
                        len(np.unique(pts1, axis=0)) >= 5
                        and len(np.unique(pts2, axis=0)) >= 5
                        and k_mat.shape == (3, 3)
                        and np.isfinite(k_mat).all()
                        and k_mat[0, 0] > 0
                        and k_mat[1, 1] > 0
                    )

                    if valid_inputs:
                        try:
                            E, mask = cv2.findEssentialMat(
                                pts1, pts2, k_mat, method=cv2.RANSAC, prob=0.999, threshold=1.0
                            )
                            if E is not None and E.shape == (3, 3):
                                _, R_rel, t_rel, _ = cv2.recoverPose(
                                    E, pts1, pts2, k_mat, mask=mask
                                )

                                # Compute real visual shift
                                shift_px = float(np.median(np.linalg.norm(pts2 - pts1, axis=1)))
                                # Scale displacement based on real visual shift (do NOT inject fake forward motion)
                                step_length_m = min(shift_px / 120.0, 0.25)
                                t_metric = t_rel * step_length_m

                                # Accumulate pose: P_world = curr_R @ P_cam + curr_t
                                curr_t = curr_t + curr_R @ t_metric
                                curr_R = curr_R @ R_rel
                                poses.append(CameraPose(R=curr_R.copy(), t=curr_t.copy()))
                                continue
                        except cv2.error:
                            pass

            # Fallback if feature matching is sparse: keep camera stationary (NO artificial forward drift)
            poses.append(CameraPose(R=curr_R.copy(), t=curr_t.copy()))

        return poses

    def frame_to_point_cloud(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        normals: np.ndarray,
        intrinsics: CameraIntrinsics,
        pose: CameraPose,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Backproject single RGB-D frame into 3D world coordinates.

        Returns:
            points_world: (N, 3) 3D coordinates in meters
            colors: (N, 3) RGB values normalized in [0, 1]
            normals_world: (N, 3) unit normal vectors in world frame
        """
        h, w = depth_m.shape
        step = self.subsample_step

        u_grid, v_grid = np.meshgrid(
            np.arange(0, w, step, dtype=np.float32),
            np.arange(0, h, step, dtype=np.float32)
        )

        z = depth_m[::step, ::step]
        valid_mask = (z > 0.2) & (z < 15.0) & ~np.isnan(z)

        u = u_grid[valid_mask]
        v = v_grid[valid_mask]
        z_vals = z[valid_mask]

        # Camera frame backprojection
        x_cam = (u - intrinsics.cx) * z_vals / intrinsics.fx
        y_cam = (v - intrinsics.cy) * z_vals / intrinsics.fy
        z_cam = z_vals
        pts_cam = np.column_stack([x_cam, y_cam, z_cam])

        # Colors
        colors_sub = rgb[::step, ::step][valid_mask].astype(np.float32) / 255.0

        # Normals in camera frame
        norm_sub = normals[::step, ::step][valid_mask]

        # Transform to world frame
        pts_world = pose.transform_points(pts_cam)
        norm_world = (pose.R @ norm_sub.T).T

        return pts_world, colors_sub, norm_world

    def fuse_frames(
        self,
        frames_rgb: List[np.ndarray],
        depth_maps: List[np.ndarray],
        normal_maps: List[np.ndarray],
        intrinsics: CameraIntrinsics,
        poses: List[CameraPose],
    ) -> Dict[str, Any]:
        """Fuse all keyframes into a unified voxel-downsampled 3D point cloud."""
        all_pts = []
        all_colors = []
        all_normals = []

        for rgb, depth, norm, pose in zip(frames_rgb, depth_maps, normal_maps, poses):
            pts_w, col, norm_w = self.frame_to_point_cloud(rgb, depth, norm, intrinsics, pose)
            all_pts.append(pts_w)
            all_colors.append(col)
            all_normals.append(norm_w)

        merged_pts = np.vstack(all_pts)
        merged_colors = np.vstack(all_colors)
        merged_normals = np.vstack(all_normals)

        # Voxel grid downsampling for uniform spatial density
        pts_down, colors_down, normals_down = self.voxel_downsample(
            merged_pts, merged_colors, merged_normals, self.voxel_size
        )

        # Remove statistical outliers
        clean_pts, clean_col, clean_norm = self.remove_statistical_outliers(
            pts_down, colors_down, normals_down
        )

        return {
            "points": clean_pts,
            "colors": clean_col,
            "normals": clean_norm,
            "total_points_raw": len(merged_pts),
            "total_points_fused": len(clean_pts),
        }

    @staticmethod
    def voxel_downsample(
        points: np.ndarray,
        colors: np.ndarray,
        normals: np.ndarray,
        voxel_size: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fast 1D hash voxel grid spatial downsampling."""
        if len(points) == 0:
            return points, colors, normals

        voxel_indices = np.floor(points / voxel_size).astype(np.int64)
        h1 = voxel_indices[:, 0] * 73856093
        h2 = voxel_indices[:, 1] * 19349663
        h3 = voxel_indices[:, 2] * 83492791
        hash_keys = h1 ^ h2 ^ h3

        _, unique_idx = np.unique(hash_keys, return_index=True)
        return points[unique_idx], colors[unique_idx], normals[unique_idx]

    def remove_statistical_outliers(
        self,
        points: np.ndarray,
        colors: np.ndarray,
        normals: np.ndarray,
        k_neighbors: int = 15,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Remove floating noise points by distance to k-nearest neighbors."""
        if len(points) < k_neighbors * 2:
            return points, colors, normals

        from scipy.spatial import cKDTree

        # If point cloud is large, sample up to 10k points for KD-Tree to keep performance instant
        if len(points) > 15000:
            sample_mask = np.random.choice(len(points), 10000, replace=False)
            tree = cKDTree(points[sample_mask])
        else:
            tree = cKDTree(points)

        distances, _ = tree.query(points, k=min(k_neighbors, 15))
        mean_distances = np.mean(distances[:, 1:], axis=1)

        mu = np.mean(mean_distances)
        sigma = np.std(mean_distances)
        threshold = mu + self.outlier_std_ratio * sigma

        inliers = mean_distances <= threshold
        return points[inliers], colors[inliers], normals[inliers]
