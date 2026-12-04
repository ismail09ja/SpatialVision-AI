"""Photorealistic planar texture baking and UV mapping module.

Projects video keyframes onto 3D reconstructed planes and bakes perspective-rectified
image textures for Blender, AutoCAD, Unity, and WebGL rendering.
"""

import os
from typing import List, Dict, Any, Tuple, Optional
import cv2
import numpy as np
from src.ingest.video_loader import CameraIntrinsics
from src.geometry.planar_segmentation import SurfacePlane
from src.reconstruction.point_cloud import CameraPose


class TextureBaker:
    """Extracts, rectifies, and bakes photorealistic textures from video keyframes onto 3D planes."""

    def __init__(self, target_texture_dim: int = 1024):
        self.target_texture_dim = target_texture_dim

    def find_best_viewing_keyframe(
        self,
        plane: SurfacePlane,
        keyframes: List[np.ndarray],
        poses: List[CameraPose],
    ) -> int:
        """Find the keyframe where the camera is facing the plane most directly."""
        best_idx = 0
        best_alignment = -1.0

        plane_normal = plane.normal

        for i, pose in enumerate(poses):
            # Camera forward optical axis in world coordinates: Z axis of camera rotation matrix
            cam_optical_axis = pose.R[:, 2]

            # We want optical axis pointing directly opposite to plane normal: dot(cam_optical_axis, -plane_normal)
            alignment = float(np.dot(cam_optical_axis, -plane_normal))

            if alignment > best_alignment:
                best_alignment = alignment
                best_idx = i

        return best_idx

    def bake_plane_texture(
        self,
        plane: SurfacePlane,
        keyframes: List[np.ndarray],
        poses: List[CameraPose],
        intrinsics: CameraIntrinsics,
        output_texture_path: str,
    ) -> Optional[str]:
        """Rectify the camera perspective and bake a flat image texture for the 3D plane."""
        if len(plane.boundary_polygon_3d) < 3 or len(keyframes) == 0:
            return None

        best_kf_idx = self.find_best_viewing_keyframe(plane, keyframes, poses)
        frame_rgb = keyframes[best_kf_idx]
        pose = poses[best_kf_idx]
        h_img, w_img = frame_rgb.shape[:2]

        # Get 4 corners of plane in 3D: Use plane bounding rectangle in its 2D orthonormal frame
        n = plane.normal / np.linalg.norm(plane.normal)
        arbitrary = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u_axis = np.cross(arbitrary, n)
        u_axis /= np.linalg.norm(u_axis)
        v_axis = np.cross(n, u_axis)
        # Ensure v_axis points UP (-Y in camera space) for vertical walls so textures are right-side-up
        if abs(n[1]) < 0.75 and v_axis[1] > 0:
            v_axis = -v_axis

        centroid = np.mean(plane.inlier_points, axis=0)

        # 2D coordinates of inliers
        centered = plane.inlier_points - centroid
        u_vals = np.dot(centered, u_axis)
        v_vals = np.dot(centered, v_axis)

        u_min, u_max = float(np.percentile(u_vals, 3)), float(np.percentile(u_vals, 97))
        v_min, v_max = float(np.percentile(v_vals, 3)), float(np.percentile(v_vals, 97))

        # 4 corners in 3D: Top-Left, Top-Right, Bottom-Right, Bottom-Left
        corners_3d = np.array([
            centroid + u_min * u_axis + v_max * v_axis,
            centroid + u_max * u_axis + v_max * v_axis,
            centroid + u_max * u_axis + v_min * v_axis,
            centroid + u_min * u_axis + v_min * v_axis,
        ])

        # Project 4 corners into camera coordinate frame: P_cam = R^T * (P_world - t)
        R_inv = pose.R.T
        corners_cam = (R_inv @ (corners_3d - pose.t.T).T).T

        # Pinhole projection to pixel coordinates (u, v)
        z_c = corners_cam[:, 2]
        if np.any(z_c <= 0.1):
            # In front of camera check
            z_c = np.maximum(z_c, 0.2)

        px_u = (corners_cam[:, 0] * intrinsics.fx / z_c) + intrinsics.cx
        px_v = (corners_cam[:, 1] * intrinsics.fy / z_c) + intrinsics.cy
        src_quad = np.column_stack([px_u, px_v]).astype(np.float32)

        # Clip source points to frame bounds
        src_quad[:, 0] = np.clip(src_quad[:, 0], 0, w_img - 1)
        src_quad[:, 1] = np.clip(src_quad[:, 1], 0, h_img - 1)

        # Determine target texture resolution preserving physical aspect ratio
        span_w = max(0.5, u_max - u_min)
        span_h = max(0.5, v_max - v_min)
        aspect = span_w / span_h

        if aspect >= 1.0:
            tex_w = self.target_texture_dim
            tex_h = max(256, int(self.target_texture_dim / aspect))
        else:
            tex_h = self.target_texture_dim
            tex_w = max(256, int(self.target_texture_dim * aspect))

        dst_quad = np.array([
            [0, 0],
            [tex_w - 1, 0],
            [tex_w - 1, tex_h - 1],
            [0, tex_h - 1],
        ], dtype=np.float32)

        try:
            # Perspective transformation matrix
            M = cv2.getPerspectiveTransform(src_quad, dst_quad)
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            warped_tex = cv2.warpPerspective(frame_bgr, M, (tex_w, tex_h))

            # Enhance contrast and lighting slightly for photorealism
            lab = cv2.cvtColor(warped_tex, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            enhanced = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

            os.makedirs(os.path.dirname(os.path.abspath(output_texture_path)), exist_ok=True)
            cv2.imwrite(output_texture_path, enhanced, [cv2.IMWRITE_JPEG_QUALITY, 92])

            # Attach 3D quad corners and texture info to plane object
            plane.baked_texture_path = output_texture_path
            plane.baked_corners_3d = corners_3d
            plane.baked_aspect = aspect

            return output_texture_path
        except Exception:
            return None
