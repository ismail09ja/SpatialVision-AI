"""Synthetic room walkthrough video generator with known ground truth dimensions.

Used for testing, benchmarking accuracy, and running instant demo walkthroughs.
"""

import os
from typing import Dict, Any, Tuple
import cv2
import numpy as np


class SyntheticRoomGenerator:
    """Generates a 3D textured room walkthrough video with exact ground-truth metric dimensions."""

    def __init__(
        self,
        room_length_m: float = 5.0,  # X axis: 5 meters
        room_width_m: float = 4.0,   # Z axis: 4 meters
        room_height_m: float = 2.8,  # Y axis: 2.8 meters
        cam_height_m: float = 1.5,   # Typical handheld camera height
        fps: int = 30,
        duration_sec: float = 4.0,
        width: int = 640,
        height: int = 480,
    ):
        self.length = room_length_m
        self.width = room_width_m
        self.height = room_height_m
        self.cam_height = cam_height_m
        self.fps = fps
        self.duration_sec = duration_sec
        self.w = width
        self.h = height

    def get_ground_truth_metrics(self) -> Dict[str, Any]:
        """Return the exact mathematical ground truth dimensions and areas."""
        floor_area = self.length * self.width
        ceiling_area = floor_area
        wall_x_area = self.length * self.height  # 2 walls (front, back)
        wall_z_area = self.width * self.height   # 2 walls (left, right)
        total_wall_area = 2 * (wall_x_area + wall_z_area)
        volume = self.length * self.width * self.height

        return {
            "dimensions_m": {
                "length_x": self.length,
                "width_z": self.width,
                "height_y": self.height,
            },
            "areas_sq_meters": {
                "floor_area": floor_area,
                "ceiling_area": ceiling_area,
                "wall_front_back_each": wall_x_area,
                "wall_left_right_each": wall_z_area,
                "total_wall_area": total_wall_area,
                "total_surface_area": floor_area + ceiling_area + total_wall_area,
            },
            "volume_m3": volume,
        }

    def generate_video(self, output_path: str) -> str:
        """Render and save an animated walkthrough video of the room."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, float(self.fps), (self.w, self.h))

        total_frames = int(self.fps * self.duration_sec)

        # Camera pinhole intrinsics
        fx = fy = 0.8 * self.w
        cx = self.w / 2.0
        cy = self.h / 2.0

        # Room bounds centered at origin: X in [-L/2, L/2], Z in [0.5, W+0.5], Y in [0, H]
        z_max = self.width + 0.5
        y_floor, y_ceil = -self.cam_height, self.height - self.cam_height

        # Precompute static camera ray grid once
        u, v = np.meshgrid(np.arange(self.w, dtype=np.float32), np.arange(self.h, dtype=np.float32))
        base_ray_x = (u - cx) / fx
        base_ray_y = (v - cy) / fy
        base_ray_z = np.ones_like(base_ray_x)

        ray_len = np.sqrt(base_ray_x**2 + base_ray_y**2 + base_ray_z**2)
        base_ray_x /= ray_len
        base_ray_y /= ray_len
        base_ray_z /= ray_len

        safe_ray_y = np.where(np.abs(base_ray_y) < 1e-4, 1e-4, base_ray_y)

        for i in range(total_frames):
            t = i / float(total_frames)
            cam_x = 0.3 * np.sin(2 * np.pi * t)
            cam_z = 0.2 + 1.2 * t
            cam_yaw = 0.15 * np.sin(2 * np.pi * t)

            frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)

            # Apply yaw rotation
            cos_y, sin_y = np.cos(cam_yaw), np.sin(cam_yaw)
            rot_ray_x = cos_y * base_ray_x + sin_y * base_ray_z
            rot_ray_z = -sin_y * base_ray_x + cos_y * base_ray_z

            # Ray intersect with floor
            t_floor = np.where(base_ray_y > 0.01, y_floor / -safe_ray_y, 999.0)
            t_floor = np.where(t_floor > 0, t_floor, 999.0)

            # Ray intersect with ceiling
            t_ceil = np.where(base_ray_y < -0.01, y_ceil / -safe_ray_y, 999.0)
            t_ceil = np.where(t_ceil > 0, t_ceil, 999.0)

            # Ray intersect with back wall (Z = z_max)
            safe_rot_z = np.where(rot_ray_z > 0.01, rot_ray_z, 1e-4)
            t_back = np.where(rot_ray_z > 0.01, (z_max - cam_z) / safe_rot_z, 999.0)
            t_back = np.where(t_back > 0, t_back, 999.0)

            # Closest intersection
            t_hit = np.minimum(t_floor, np.minimum(t_ceil, t_back))

            # Hit coordinates
            hit_x = cam_x + t_hit * rot_ray_x
            hit_z = cam_z + t_hit * rot_ray_z

            is_floor = (t_hit == t_floor) & (t_hit < 900.0)
            is_ceil = (t_hit == t_ceil) & (t_hit < 900.0)
            is_wall = (t_hit == t_back) & (t_hit < 900.0)

            # Checkerboard / tile pattern for floor
            floor_tile = ((np.floor(hit_x * 2) + np.floor(hit_z * 2)) % 2 == 0)
            floor_color = np.zeros((self.h, self.w, 3), dtype=np.uint8)
            floor_color[floor_tile] = [180, 160, 130]
            floor_color[~floor_tile] = [140, 120, 90]

            # Ceiling: soft off-white
            ceil_color = np.full((self.h, self.w, 3), [235, 235, 240], dtype=np.uint8)

            # Wall: warm light gray with subtle vertical panels
            wall_panel = (np.sin(hit_x * 8) > 0.9).astype(np.uint8) * 30
            wall_b = np.clip(210 - wall_panel, 150, 240).astype(np.uint8)
            wall_g = np.clip(215 - wall_panel, 150, 245).astype(np.uint8)
            wall_r = np.clip(220 - wall_panel, 150, 250).astype(np.uint8)
            wall_color = np.stack([wall_b, wall_g, wall_r], axis=-1)

            # Composite
            frame[is_floor] = floor_color[is_floor]
            frame[is_ceil] = ceil_color[is_ceil]
            frame[is_wall] = wall_color[is_wall]

            # Vignette / ambient shading
            shade = np.clip(1.0 - (t_hit / 8.0) * 0.4, 0.4, 1.0)[:, :, np.newaxis]
            frame = (frame.astype(np.float32) * shade).astype(np.uint8)

            out.write(frame)

        out.release()
        return output_path
