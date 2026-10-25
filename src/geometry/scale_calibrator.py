"""Metric scale anchor and interactive calibration module."""

from typing import List, Dict, Any, Tuple
import numpy as np
from src.geometry.planar_segmentation import SurfacePlane


class MetricScaleCalibrator:
    """Manages physical metric scale calibration for monocular 3D spatial measurements."""

    def __init__(self, current_scale_factor: float = 1.0):
        self.scale_factor = current_scale_factor

    def compute_scale_from_reference(
        self, estimated_distance_m: float, ground_truth_distance_m: float
    ) -> float:
        """Calculate scale correction factor from a known reference dimension.

        Example: If estimated door width is 0.75m but true door is 0.90m,
        scale factor becomes 0.90 / 0.75 = 1.20.
        """
        if estimated_distance_m <= 1e-4:
            raise ValueError("Estimated reference distance must be greater than zero.")
        self.scale_factor = ground_truth_distance_m / estimated_distance_m
        return self.scale_factor

    def compute_scale_from_camera_height(
        self, floor_plane: SurfacePlane, nominal_cam_height_m: float = 1.5
    ) -> float:
        """Estimate scale correction factor using the camera height prior above floor plane."""
        # Mean distance of floor plane points along vertical axis
        mean_floor_dist = float(np.abs(np.mean(floor_plane.inlier_points[:, 1])))
        if mean_floor_dist > 0.2:
            self.scale_factor = nominal_cam_height_m / mean_floor_dist
        return self.scale_factor

    def apply_scale_to_points(self, points_3d: np.ndarray) -> np.ndarray:
        """Linearly scale 3D spatial coordinates."""
        return points_3d * self.scale_factor

    def apply_scale_to_planes(self, planes: List[SurfacePlane]) -> List[SurfacePlane]:
        """Apply scale calibration across all segmented surface planes.

        Area scales by s^2, lengths scale by s.
        """
        s = self.scale_factor
        s2 = s * s

        calibrated_planes: List[SurfacePlane] = []
        for p in planes:
            calibrated_p = SurfacePlane(
                plane_id=p.plane_id,
                label=p.label,
                normal=p.normal,
                d=p.d * s,
                inlier_points=p.inlier_points * s,
                inlier_colors=p.inlier_colors,
                area_sq_meters=p.area_sq_meters * s2,
                perimeter_meters=p.perimeter_meters * s,
                dimensions_m=(p.dimensions_m[0] * s, p.dimensions_m[1] * s),
                boundary_polygon_3d=p.boundary_polygon_3d * s,
            )
            calibrated_planes.append(calibrated_p)

        return calibrated_planes
