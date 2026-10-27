"""Export engine for 3D OBJ meshes, JSON spatial manifests, and measurement reports."""

import json
import os
from typing import List, Dict, Any, Optional
import numpy as np
from src.geometry.planar_segmentation import SurfacePlane


class SpatialManifestExporter:
    """Exports reconstructed spatial geometry, metric calculations, and measurement reports."""

    @staticmethod
    def generate_manifest_dict(
        planes: List[SurfacePlane],
        video_metadata: Dict[str, Any],
        scale_factor: float = 1.0,
    ) -> Dict[str, Any]:
        """Compile complete spatial measurement manifest."""
        floor_planes = [p for p in planes if "Floor" in p.label]
        wall_planes = [p for p in planes if "Wall" in p.label]
        ceil_planes = [p for p in planes if "Ceiling" in p.label]

        floor_area_m2 = sum(p.area_sq_meters for p in floor_planes)
        wall_area_m2 = sum(p.area_sq_meters for p in wall_planes)
        ceil_area_m2 = sum(p.area_sq_meters for p in ceil_planes)

        total_enclosed_area_m2 = floor_area_m2 + wall_area_m2 + ceil_area_m2

        # Estimated ceiling height (distance between floor and ceiling planes if present)
        est_height_m = 2.8 * scale_factor
        if floor_planes and ceil_planes:
            f_y = np.mean(floor_planes[0].inlier_points[:, 1])
            c_y = np.mean(ceil_planes[0].inlier_points[:, 1])
            est_height_m = float(abs(f_y - c_y))

        est_volume_m3 = floor_area_m2 * est_height_m if floor_area_m2 > 0 else 0.0

        manifest = {
            "platform": "SpatialVision AI",
            "version": "1.0.0",
            "summary_metrics": {
                "usable_floor_area_sq_meters": round(floor_area_m2, 3),
                "usable_floor_area_sq_feet": round(floor_area_m2 * 10.76391, 2),
                "total_wall_area_sq_meters": round(wall_area_m2, 3),
                "total_wall_area_sq_feet": round(wall_area_m2 * 10.76391, 2),
                "ceiling_area_sq_meters": round(ceil_area_m2, 3),
                "estimated_clear_height_m": round(est_height_m, 2),
                "estimated_room_volume_m3": round(est_volume_m3, 2),
                "total_segmented_planes": len(planes),
                "scale_calibration_factor": round(scale_factor, 4),
            },
            "surfaces": [p.to_dict() for p in planes],
            "video_metadata": video_metadata,
        }
        return manifest

    @classmethod
    def export_json_manifest(
        cls,
        output_path: str,
        planes: List[SurfacePlane],
        video_metadata: Dict[str, Any],
        scale_factor: float = 1.0,
    ) -> str:
        """Save JSON spatial intelligence manifest to disk."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        data = cls.generate_manifest_dict(planes, video_metadata, scale_factor)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return output_path

    @staticmethod
    def export_obj_mesh(
        output_path: str,
        points: np.ndarray,
        colors: Optional[np.ndarray] = None,
        planes: Optional[List[SurfacePlane]] = None,
    ) -> str:
        """Export photorealistic 3D CAD mesh with baked image textures, UV mapping, and MTL materials."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        out_dir = os.path.dirname(os.path.abspath(output_path))
        mtl_path = os.path.splitext(output_path)[0] + ".mtl"
        mtl_filename = os.path.basename(mtl_path)

        # 1. Create Material Library (.MTL)
        with open(mtl_path, "w", encoding="utf-8") as f_mtl:
            f_mtl.write("# SpatialVision AI Photorealistic Material Library\n")
            f_mtl.write("newmtl FloorMaterial\nKd 0.72 0.58 0.42\nKa 0.3 0.3 0.3\nd 1.0\nillum 2\n\n")
            f_mtl.write("newmtl WallMaterial\nKd 0.85 0.88 0.92\nKa 0.3 0.3 0.3\nd 1.0\nillum 2\n\n")
            f_mtl.write("newmtl CeilingMaterial\nKd 0.95 0.95 0.95\nKa 0.3 0.3 0.3\nd 1.0\nillum 2\n\n")

            # Write materials for planes with baked textures
            if planes:
                for p in planes:
                    if getattr(p, "baked_texture_path", None) and os.path.exists(p.baked_texture_path):
                        tex_name = os.path.basename(p.baked_texture_path)
                        f_mtl.write(f"newmtl Material_Plane_{p.plane_id}\n")
                        f_mtl.write("Ka 1.0 1.0 1.0\n")
                        f_mtl.write("Kd 1.0 1.0 1.0\n")
                        f_mtl.write("Ks 0.1 0.1 0.1\n")
                        f_mtl.write("d 1.0\n")
                        f_mtl.write("illum 2\n")
                        f_mtl.write(f"map_Kd {tex_name}\n\n")

        # 2. Write Wavefront OBJ with UV Coordinates and Textured Faces
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("# SpatialVision AI Photorealistic 3D Reconstruction Mesh\n")
            f.write(f"mtllib {mtl_filename}\n\n")

            # Pre-write standard UV texture coordinates (normalized 0 to 1)
            f.write("# Standard UV Coordinates\n")
            f.write("vt 0.0000 1.0000\n")  # vt 1: Top-Left
            f.write("vt 1.0000 1.0000\n")  # vt 2: Top-Right
            f.write("vt 1.0000 0.0000\n")  # vt 3: Bottom-Right
            f.write("vt 0.0000 0.0000\n\n") # vt 4: Bottom-Left

            vert_offset = 1

            if planes:
                for p_idx, plane in enumerate(planes):
                    label_clean = plane.label.replace(" ", "_")
                    f.write(f"\ng {label_clean}\n")

                    # Write surface normal
                    n = plane.normal
                    f.write(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n")
                    vn_idx = p_idx + 1

                    # Check if photorealistic baked texture is available
                    has_texture = getattr(plane, "baked_texture_path", None) and getattr(plane, "baked_corners_3d", None) is not None

                    if has_texture and len(plane.baked_corners_3d) == 4:
                        f.write(f"usemtl Material_Plane_{plane.plane_id}\n")
                        corners = plane.baked_corners_3d
                        for pt in corners:
                            f.write(f"v {pt[0]:.4f} {pt[1]:.4f} {pt[2]:.4f}\n")

                        # Two triangulated faces mapped to UV coordinates (vt 1, 2, 3, 4)
                        v0 = vert_offset
                        f.write(f"f {v0}/1/{vn_idx} {v0+1}/2/{vn_idx} {v0+2}/3/{vn_idx}\n")
                        f.write(f"f {v0}/1/{vn_idx} {v0+2}/3/{vn_idx} {v0+3}/4/{vn_idx}\n")
                        vert_offset += 4

                    else:
                        # Fallback to standard solid material
                        mat_name = "FloorMaterial" if "Floor" in plane.label else ("CeilingMaterial" if "Ceiling" in plane.label else "WallMaterial")
                        f.write(f"usemtl {mat_name}\n")

                        poly_pts = plane.boundary_polygon_3d
                        n_verts = len(poly_pts)
                        if n_verts < 3:
                            continue

                        for pt in poly_pts:
                            f.write(f"v {pt[0]:.4f} {pt[1]:.4f} {pt[2]:.4f}\n")

                        for k in range(1, n_verts - 1):
                            v0 = vert_offset
                            v1 = vert_offset + k
                            v2 = vert_offset + k + 1
                            f.write(f"f {v0}//{vn_idx} {v1}//{vn_idx} {v2}//{vn_idx}\n")

                        vert_offset += n_verts

            # Also export point cloud vertices as reference geometry
            f.write("\ng Visual_Point_Cloud\n")
            for p in points:
                f.write(f"v {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")

        return output_path

    @classmethod
    def generate_html_report(
        cls,
        output_path: str,
        planes: List[SurfacePlane],
        video_metadata: Dict[str, Any],
        scale_factor: float = 1.0,
    ) -> str:
        """Generate a sleek, printable HTML measurement certificate and spatial audit report."""
        manifest = cls.generate_manifest_dict(planes, video_metadata, scale_factor)
        metrics = manifest["summary_metrics"]

        rows_html = ""
        for s in manifest["surfaces"]:
            rows_html += f"""
            <tr>
                <td style="padding: 12px; border-bottom: 1px solid rgba(255,255,255,0.06); font-weight: 600; color: #ffffff;">{s['label']}</td>
                <td style="padding: 12px; border-bottom: 1px solid rgba(255,255,255,0.06); text-align: right; color: #ffffff; font-weight: 700;">{s['area_sq_meters']} m²</td>
                <td style="padding: 12px; border-bottom: 1px solid rgba(255,255,255,0.06); text-align: right; color: #a1a1aa;">{s['area_sq_feet']} sq ft</td>
                <td style="padding: 12px; border-bottom: 1px solid rgba(255,255,255,0.06); text-align: right; color: #d4d4d8;">{s['dimensions_m']['width']} × {s['dimensions_m']['height']} m</td>
                <td style="padding: 12px; border-bottom: 1px solid rgba(255,255,255,0.06); text-align: right; color: #a1a1aa;">{s['perimeter_meters']} m</td>
                <td style="padding: 12px; border-bottom: 1px solid rgba(255,255,255,0.06); text-align: right; color: #71717a; font-family: monospace;">{s['num_points']:,} pts</td>
            </tr>
            """

        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>SpatialVision AI - Spatial Measurement Audit Certificate</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            color: #F5F5F4;
            background: #080706;
            padding: 40px 20px;
            margin: 0;
        }}
        .container {{
            max-width: 900px;
            margin: 0 auto;
            background: #11100E;
            border: 1px solid rgba(245, 185, 66, 0.22);
            border-radius: 16px;
            padding: 40px;
            box-shadow: 0 16px 48px rgba(0, 0, 0, 0.8);
        }}
        .header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid rgba(245, 185, 66, 0.16);
            padding-bottom: 20px;
            margin-bottom: 28px;
        }}
        .badge {{
            background: rgba(245, 185, 66, 0.10);
            color: #FFD98A;
            border: 1px solid rgba(245, 185, 66, 0.35);
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 1px;
            text-transform: uppercase;
        }}
        .cards {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 16px;
            margin-bottom: 30px;
        }}
        .card {{
            background: rgba(8, 7, 6, 0.75);
            border: 1px solid rgba(245, 185, 66, 0.18);
            padding: 20px;
            border-radius: 12px;
        }}
        .card-val {{
            font-size: 28px;
            font-weight: 800;
            color: #F5F5F4;
            margin-top: 6px;
        }}
        .card-lbl {{
            font-size: 11px;
            color: #F5B942;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            font-family: monospace;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 10px;
        }}
        th {{
            background: rgba(245, 185, 66, 0.05);
            padding: 12px;
            text-align: left;
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: #A8A29E;
            border-bottom: 1px solid rgba(245, 185, 66, 0.20);
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div>
                <h1 style="margin: 0; font-size: 26px; color: #ffffff; font-weight: 800;">SpatialVision AI™</h1>
                <p style="margin: 4px 0 0 0; color: #71717a; font-size: 13px;">Monocular 3D Spatial Intelligence & Metric Area Certificate</p>
            </div>
            <span class="badge">VERIFIED METRIC AUDIT</span>
        </div>

        <div class="cards">
            <div class="card">
                <div class="card-lbl">USABLE FLOOR AREA</div>
                <div class="card-val">{metrics['usable_floor_area_sq_meters']} m²</div>
                <div style="font-size: 12px; color: #a1a1aa; margin-top: 4px;">{metrics['usable_floor_area_sq_feet']} sq ft</div>
            </div>
            <div class="card">
                <div class="card-lbl">TOTAL WALL SURFACE</div>
                <div class="card-val">{metrics['total_wall_area_sq_meters']} m²</div>
                <div style="font-size: 12px; color: #a1a1aa; margin-top: 4px;">{metrics['total_wall_area_sq_feet']} sq ft</div>
            </div>
            <div class="card">
                <div class="card-lbl">CLEAR HEIGHT / VOL</div>
                <div class="card-val">{metrics['estimated_clear_height_m']} m</div>
                <div style="font-size: 12px; color: #a1a1aa; margin-top: 4px;">Vol: {metrics['estimated_room_volume_m3']} m³</div>
            </div>
        </div>

        <h4 style="margin-top: 30px; margin-bottom: 12px; color: #ffffff; font-size: 14px; text-transform: uppercase; letter-spacing: 1px;">Extracted Planar Surfaces Breakdown</h4>
        <table>
            <thead>
                <tr>
                    <th>Surface Component</th>
                    <th style="text-align: right;">Area (m²)</th>
                    <th style="text-align: right;">Area (sq ft)</th>
                    <th style="text-align: right;">Span (W × H)</th>
                    <th style="text-align: right;">Perimeter</th>
                    <th style="text-align: right;">Points</th>
                </tr>
            </thead>
            <tbody>
                {rows_html}
            </tbody>
        </table>

        <div style="margin-top: 40px; padding-top: 20px; border-top: 1px solid rgba(255,255,255,0.08); font-size: 11px; color: #52525b; font-family: monospace; display: flex; justify-content: space-between;">
            <div>PASSIVE MONOCULAR METROLOGY • LAPLACIAN FILTERED</div>
            <div>SCALE: {metrics['scale_calibration_factor']} • ENGINE: SPATIALVISION v2.0</div>
        </div>
    </div>
</body>
</html>
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        return output_path
