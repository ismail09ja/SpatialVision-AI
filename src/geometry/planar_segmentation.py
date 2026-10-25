"""Planar RANSAC segmentation, 2D polygon projection, and metric surface area computation."""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from scipy.spatial import ConvexHull


class SurfacePlane:
    """Represents an extracted physical plane in 3D space with computed metric properties."""

    def __init__(
        self,
        plane_id: int,
        label: str,
        normal: np.ndarray,
        d: float,
        inlier_points: np.ndarray,
        inlier_colors: np.ndarray,
        area_sq_meters: float,
        perimeter_meters: float,
        dimensions_m: Tuple[float, float],
        boundary_polygon_3d: np.ndarray,
    ):
        self.plane_id = plane_id
        self.label = label
        self.normal = normal / np.linalg.norm(normal)
        self.d = d
        self.inlier_points = inlier_points
        self.inlier_colors = inlier_colors
        self.area_sq_meters = area_sq_meters
        self.area_sq_feet = area_sq_meters * 10.76391
        self.perimeter_meters = perimeter_meters
        self.dimensions_m = dimensions_m  # (width_m, height_m)
        self.boundary_polygon_3d = boundary_polygon_3d
        self.baked_texture_path: Optional[str] = None
        self.baked_corners_3d: Optional[np.ndarray] = None
        self.baked_aspect: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plane_id": self.plane_id,
            "label": self.label,
            "normal": self.normal.tolist(),
            "d_offset": float(self.d),
            "num_points": len(self.inlier_points),
            "area_sq_meters": round(self.area_sq_meters, 3),
            "area_sq_feet": round(self.area_sq_feet, 2),
            "perimeter_meters": round(self.perimeter_meters, 2),
            "dimensions_m": {
                "width": round(self.dimensions_m[0], 2),
                "height": round(self.dimensions_m[1], 2),
            },
        }


class PlanarSurfaceSegmenter:
    """Segments a 3D point cloud into dominant architectural planes and computes metric surface areas."""

    def __init__(
        self,
        distance_threshold: float = 0.08,  # 8cm inlier tolerance
        min_inlier_ratio: float = 0.08,     # At least 8% of points to form a surface
        max_planes: int = 5,               # Up to 5 dominant planes
        ransac_iterations: int = 400,
    ):
        self.distance_threshold = distance_threshold
        self.min_inlier_ratio = min_inlier_ratio
        self.max_planes = max_planes
        self.ransac_iterations = ransac_iterations

    def fit_single_plane_ransac(
        self, points: np.ndarray
    ) -> Tuple[Optional[np.ndarray], float, np.ndarray]:
        """Fit a single plane (ax + by + cz + d = 0) using accelerated RANSAC.

        Returns:
            normal: (3,) unit vector
            d: plane offset
            inlier_indices: array of inlier indices across full point cloud
        """
        n_pts = len(points)
        if n_pts < 3:
            return None, 0.0, np.array([], dtype=int)

        # Fast hypothesis search on representative spatial subset
        if n_pts > 6000:
            eval_idx = np.random.choice(n_pts, 6000, replace=False)
            eval_pts = points[eval_idx]
        else:
            eval_pts = points
            eval_idx = None

        n_eval = len(eval_pts)
        best_count = 0
        best_normal = None
        best_d = 0.0

        for _ in range(self.ransac_iterations):
            sample_idx = np.random.choice(n_eval, 3, replace=False)
            p1, p2, p3 = eval_pts[sample_idx]

            v1 = p2 - p1
            v2 = p3 - p1
            normal = np.cross(v1, v2)
            norm_val = np.linalg.norm(normal)

            if norm_val < 1e-7:
                continue

            normal = normal / norm_val
            d = -float(np.dot(normal, p1))

            # Evaluate distance on subset
            distances = np.abs(np.dot(eval_pts, normal) + d)
            inlier_count = int(np.sum(distances < self.distance_threshold))

            if inlier_count > best_count:
                best_count = inlier_count
                best_normal = normal
                best_d = d

        if best_normal is None:
            return None, 0.0, np.array([], dtype=int)

        # Evaluate winning plane on the complete point cloud
        all_distances = np.abs(np.dot(points, best_normal) + best_d)
        full_inliers = np.where(all_distances < self.distance_threshold)[0]

        # Refine plane equation using SVD Least Squares on all inliers
        if len(full_inliers) >= 3:
            inlier_pts = points[full_inliers]
            centroid = np.mean(inlier_pts, axis=0)
            u, s, vh = np.linalg.svd(inlier_pts - centroid)
            refined_normal = vh[2, :]
            refined_normal = refined_normal / np.linalg.norm(refined_normal)
            refined_d = -float(np.dot(refined_normal, centroid))

            # Re-check inliers with refined plane
            ref_distances = np.abs(np.dot(points, refined_normal) + refined_d)
            final_inliers = np.where(ref_distances < self.distance_threshold)[0]
            return refined_normal, refined_d, final_inliers

        return best_normal, best_d, full_inliers

    def compute_plane_metric_area(
        self, inlier_points: np.ndarray, normal: np.ndarray
    ) -> Tuple[float, float, Tuple[float, float], np.ndarray]:
        """Projects 3D inliers onto 2D plane coordinate frame and computes true surface area."""
        if len(inlier_points) < 4:
            return 0.0, 0.0, (0.0, 0.0), inlier_points

        # Construct 2D orthonormal basis (u_axis, v_axis) on plane
        n = normal / np.linalg.norm(normal)
        arbitrary = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u_axis = np.cross(arbitrary, n)
        u_axis /= np.linalg.norm(u_axis)
        v_axis = np.cross(n, u_axis)

        # Origin as plane centroid
        centroid = np.mean(inlier_points, axis=0)

        # Project points to 2D coordinates (u, v)
        centered = inlier_points - centroid
        u_coords = np.dot(centered, u_axis)
        v_coords = np.dot(centered, v_axis)
        pts_2d = np.column_stack([u_coords, v_coords])

        # Filter 2D outliers (5th to 95th percentile) to avoid camera ray projection distortions
        u_p5, u_p95 = np.percentile(u_coords, [5, 95])
        v_p5, v_p95 = np.percentile(v_coords, [5, 95])
        valid_2d = (
            (u_coords >= u_p5) & (u_coords <= u_p95) &
            (v_coords >= v_p5) & (v_coords <= v_p95)
        )
        filtered_2d = pts_2d[valid_2d]

        if len(filtered_2d) < 4:
            filtered_2d = pts_2d

        try:
            hull = ConvexHull(filtered_2d)
            hull_pts_2d = filtered_2d[hull.vertices]

            # Span dimensions
            w_m = float(np.max(filtered_2d[:, 0]) - np.min(filtered_2d[:, 0]))
            h_m = float(np.max(filtered_2d[:, 1]) - np.min(filtered_2d[:, 1]))

            # Realistic usable area: bounded by convex hull and bounding envelope
            area_m2 = min(float(hull.volume), w_m * h_m)

            # Perimeter
            diffs = np.diff(hull_pts_2d, axis=0)
            perimeter = float(np.sum(np.sqrt(np.sum(diffs**2, axis=1))))
            perimeter += float(np.linalg.norm(hull_pts_2d[-1] - hull_pts_2d[0]))

            # Back-project 2D hull vertices to 3D world space
            hull_3d = centroid + hull_pts_2d[:, 0:1] * u_axis + hull_pts_2d[:, 1:2] * v_axis

            return area_m2, perimeter, (w_m, h_m), hull_3d

        except Exception:
            # Fallback to bounding box area
            w_m = float(np.ptp(u_coords)) * 0.8
            h_m = float(np.ptp(v_coords)) * 0.8
            area_m2 = w_m * h_m
            perimeter = 2 * (w_m + h_m)
            return area_m2, perimeter, (w_m, h_m), inlier_points[:4]

    def classify_plane(self, normal: np.ndarray, inlier_points: np.ndarray) -> str:
        """Classify plane semantics (Floor, Ceiling, Wall) with plain, clear names."""
        ny = abs(normal[1])
        mean_y = np.mean(inlier_points[:, 1])

        if ny > 0.75:
            return "Floor" if mean_y > 0 else "Ceiling"
        else:
            nx = abs(normal[0])
            nz = abs(normal[2])
            if nx > nz:
                return "Side Wall"
            else:
                return "Main Wall"

    def merge_coplanar_planes(
        self,
        planes: List[SurfacePlane],
        angle_thresh_deg: float = 38.0,
        dist_thresh_m: float = 0.50,
    ) -> List[SurfacePlane]:
        """Merge coplanar segments belonging to the same physical architectural surface."""
        if len(planes) <= 1:
            return planes

        cos_thresh = np.cos(np.radians(angle_thresh_deg))
        merged_groups: List[List[SurfacePlane]] = []

        # Canonicalize plane equations: ensure normal points towards camera (+Z)
        for p in planes:
            if p.normal[2] < 0:
                p.normal = -p.normal
                p.d = -p.d

        for p in planes:
            matched = False
            for group in merged_groups:
                rep = group[0]
                dot_prod = float(np.dot(p.normal, rep.normal))

                # Handle antiparallel normal vectors (same plane, opposite normal)
                test_p_d = p.d
                if dot_prod < 0:
                    dot_prod = -dot_prod
                    test_p_d = -p.d

                d_diff = abs(test_p_d - rep.d)

                if dot_prod >= cos_thresh and d_diff <= dist_thresh_m:
                    group.append(p)
                    matched = True
                    break
            if not matched:
                merged_groups.append([p])

        unified_planes: List[SurfacePlane] = []
        for idx, group in enumerate(merged_groups):
            if len(group) == 1:
                p = group[0]
                p.plane_id = idx + 1
                unified_planes.append(p)
                continue

            # Merge inliers from all coplanar slices
            all_inliers = np.vstack([g.inlier_points for g in group])
            all_cols = np.vstack([g.inlier_colors for g in group])

            if len(all_inliers) > 25000:
                sub_idx = np.random.choice(len(all_inliers), 20000, replace=False)
                all_inliers = all_inliers[sub_idx]
                all_cols = all_cols[sub_idx]

            rep = group[0]
            label = rep.label.split("#")[0].strip()
            area_m2, perim, dims, b_3d = self.compute_plane_metric_area(all_inliers, rep.normal)

            merged_p = SurfacePlane(
                plane_id=idx + 1,
                label=f"{label} #{idx + 1}",
                normal=rep.normal,
                d=rep.d,
                inlier_points=all_inliers,
                inlier_colors=all_cols,
                area_sq_meters=area_m2,
                perimeter_meters=perim,
                dimensions_m=dims,
                boundary_polygon_3d=b_3d,
            )
            unified_planes.append(merged_p)

        # If one dominant plane takes more than 55% of all inliers, filter out minor phantom fragments
        total_inliers = sum(len(p.inlier_points) for p in unified_planes)
        if total_inliers > 0:
            dominant_planes = [p for p in unified_planes if (len(p.inlier_points) / total_inliers) >= 0.20]
            if dominant_planes:
                for i, p in enumerate(dominant_planes):
                    p.plane_id = i + 1
                return dominant_planes

        return unified_planes

    def segment_surfaces(
        self, points: np.ndarray, colors: np.ndarray
    ) -> Tuple[List[SurfacePlane], np.ndarray]:
        """Perform sequential RANSAC to extract all primary planes in scene.

        Returns:
            planes: List of extracted SurfacePlane instances
            remaining_points: Remaining unsegmented 3D points
        """
        remaining_pts = points.copy()
        remaining_col = colors.copy()
        min_inliers = int(len(points) * self.min_inlier_ratio)

        extracted_planes: List[SurfacePlane] = []

        for p_idx in range(self.max_planes):
            if len(remaining_pts) < min_inliers:
                break

            normal, d, inlier_indices = self.fit_single_plane_ransac(remaining_pts)

            if normal is None or len(inlier_indices) < min_inliers:
                break

            inlier_pts = remaining_pts[inlier_indices]
            inlier_cols = remaining_col[inlier_indices]

            label = self.classify_plane(normal, inlier_pts)
            area_m2, perim, dims, boundary_3d = self.compute_plane_metric_area(inlier_pts, normal)

            plane_obj = SurfacePlane(
                plane_id=p_idx + 1,
                label=f"{label} #{p_idx + 1}",
                normal=normal,
                d=d,
                inlier_points=inlier_pts,
                inlier_colors=inlier_cols,
                area_sq_meters=area_m2,
                perimeter_meters=perim,
                dimensions_m=dims,
                boundary_polygon_3d=boundary_3d,
            )
            extracted_planes.append(plane_obj)

            # Remove inliers from pool
            mask = np.ones(len(remaining_pts), dtype=bool)
            mask[inlier_indices] = False
            remaining_pts = remaining_pts[mask]
            remaining_col = remaining_col[mask]

        # Robust Fallback: if no plane passed the threshold, fit the single dominant plane
        if len(extracted_planes) == 0 and len(points) >= 10:
            normal, d, inlier_indices = self.fit_single_plane_ransac(points)
            if normal is not None and len(inlier_indices) >= 3:
                inlier_pts = points[inlier_indices]
                inlier_cols = colors[inlier_indices]
                label = self.classify_plane(normal, inlier_pts)
                area_m2, perim, dims, b_3d = self.compute_plane_metric_area(inlier_pts, normal)
                fallback_p = SurfacePlane(
                    plane_id=1,
                    label=f"{label} #1",
                    normal=normal,
                    d=d,
                    inlier_points=inlier_pts,
                    inlier_colors=inlier_cols,
                    area_sq_meters=area_m2,
                    perimeter_meters=perim,
                    dimensions_m=dims,
                    boundary_polygon_3d=b_3d,
                )
                extracted_planes.append(fallback_p)

        unified_planes = self.merge_coplanar_planes(extracted_planes)
        return unified_planes, remaining_pts
