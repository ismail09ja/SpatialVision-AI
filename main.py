"""SpatialVision AI: Main execution and CLI entry point."""

import argparse
import os
import sys

from src.pipeline import SpatialVisionPipeline
from src.export.spatial_manifest import SpatialManifestExporter
from src.ingest.synthetic_generator import SyntheticRoomGenerator


def run_cli():
    parser = argparse.ArgumentParser(description="SpatialVision AI - Monocular 3D Reconstruction & Metric Area Engine")
    parser.add_argument("--video", type=str, default=None, help="Path to input walkthrough video (.mp4/.mov)")
    parser.add_argument("--generate-demo", action="store_true", help="Generate synthetic benchmark walkthrough video")
    parser.add_argument("--output-dir", type=str, default="output", help="Directory for exported deliverables")
    parser.add_argument("--scale", type=float, default=1.0, help="Metric scale calibration factor")
    parser.add_argument("--keyframes", type=int, default=16, help="Target number of keyframes")

    args = parser.parse_args()

    video_path = args.video
    os.makedirs(args.output_dir, exist_ok=True)

    if args.generate_demo or not video_path:
        demo_path = os.path.join(args.output_dir, "benchmark_room.mp4")
        print(f"[Demo Mode] Generating synthetic benchmark room walkthrough video -> {demo_path}")
        gen = SyntheticRoomGenerator(
            room_length_m=5.0,
            room_width_m=4.0,
            room_height_m=2.8,
            duration_sec=3.0,
            fps=24,
        )
        gen.generate_video(demo_path)
        video_path = demo_path
        gt = gen.get_ground_truth_metrics()
        print(f"  * Ground Truth Dimensions: 5.0m (L) x 4.0m (W) x 2.8m (H)")
        print(f"  * Ground Truth Floor Area: {gt['areas_sq_meters']['floor_area']} m² (215.3 sq ft)")

    print(f"\n[Processing] Running SpatialVision AI Pipeline on: {video_path}", flush=True)
    pipeline = SpatialVisionPipeline(target_keyframes=args.keyframes)

    def print_progress(stage, frac):
        print(f"  [{int(frac * 100):3d}%] {stage}", flush=True)

    results = pipeline.run(
        video_path=video_path,
        scale_calibration_factor=args.scale,
        progress_callback=print_progress,
    )

    manifest = results["manifest"]
    summary = manifest["summary_metrics"]

    print("\n" + "=" * 60)
    print("           SPATIAL METRIC MEASUREMENT RESULTS")
    print("=" * 60)
    print(f"  Usable Floor Area:      {summary['usable_floor_area_sq_meters']} m² ({summary['usable_floor_area_sq_feet']} sq ft)")
    print(f"  Total Wall Area:        {summary['total_wall_area_sq_meters']} m² ({summary['total_wall_area_sq_feet']} sq ft)")
    print(f"  Clear Ceiling Height:   {summary['estimated_clear_height_m']} m")
    print(f"  Estimated Volume:       {summary['estimated_room_volume_m3']} m³")
    print(f"  Processing Time:        {results['processing_time_sec']}s")
    print("=" * 60)

    print("\n[Exporting] Generating deliverables...")
    json_path = os.path.join(args.output_dir, "spatial_manifest.json")
    obj_path = os.path.join(args.output_dir, "reconstruction_mesh.obj")
    html_path = os.path.join(args.output_dir, "measurement_certificate.html")

    SpatialManifestExporter.export_json_manifest(json_path, results["planes"], manifest["video_metadata"], args.scale)
    SpatialManifestExporter.export_obj_mesh(obj_path, results["points"], results["colors"], results["planes"])
    SpatialManifestExporter.generate_html_report(html_path, results["planes"], manifest["video_metadata"], args.scale)

    print(f"  -> Spatial Manifest (JSON):   {json_path}")
    print(f"  -> 3D Wavefront Mesh (.OBJ): {obj_path}")
    print(f"  -> Audit Certificate (HTML): {html_path}")
    print("\nDone! To open the interactive Web UI, run: streamlit run src/ui/app.py\n")


if __name__ == "__main__":
    run_cli()
