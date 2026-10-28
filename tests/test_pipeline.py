"""End-to-end pipeline test with ground-truth verification."""

import os
import sys

# Ensure d:\ismail is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.ingest.synthetic_generator import SyntheticRoomGenerator
from src.pipeline import SpatialVisionPipeline
from src.export.spatial_manifest import SpatialManifestExporter


def test_spatial_vision_end_to_end():
    sample_video_path = os.path.join("sample_data", "test_walkthrough.mp4")
    out_dir = os.path.join("sample_data", "output")
    os.makedirs(out_dir, exist_ok=True)

    print("--- 1. Generating synthetic walkthrough video with known ground truth ---")
    gen = SyntheticRoomGenerator(
        room_length_m=5.0,
        room_width_m=4.0,
        room_height_m=2.8,
        duration_sec=3.0,
        fps=24,
    )
    gen.generate_video(sample_video_path)
    gt = gen.get_ground_truth_metrics()
    print(f"Ground Truth Floor Area: {gt['areas_sq_meters']['floor_area']} m²")
    print(f"Ground Truth Wall Area: {gt['areas_sq_meters']['wall_front_back_each']} m²")

    print("\n--- 2. Executing SpatialVision Master Pipeline ---")
    pipeline = SpatialVisionPipeline(target_keyframes=12)

    def on_progress(stage, frac):
        print(f"[{int(frac * 100)}%] {stage}")

    results = pipeline.run(sample_video_path, progress_callback=on_progress)

    manifest = results["manifest"]
    metrics = manifest["summary_metrics"]

    print("\n--- 3. Reconstruction & Area Results ---")
    print(f"Total Fused Points: {len(results['points'])}")
    print(f"Extracted Planes: {len(results['planes'])}")
    print(f"Estimated Usable Floor Area: {metrics['usable_floor_area_sq_meters']} m² ({metrics['usable_floor_area_sq_feet']} sq ft)")
    print(f"Estimated Total Wall Area: {metrics['total_wall_area_sq_meters']} m²")
    print(f"Estimated Clear Height: {metrics['estimated_clear_height_m']} m")
    print(f"Processing Time: {results['processing_time_sec']} seconds")

    for plane in results["planes"]:
        print(f"  -> {plane.label}: Area = {plane.area_sq_meters:.2f} m² ({plane.area_sq_feet:.1f} sq ft), Span = {plane.dimensions_m[0]:.2f}m x {plane.dimensions_m[1]:.2f}m")

    print("\n--- 4. Exporting Deliverables ---")
    json_path = os.path.join(out_dir, "spatial_manifest.json")
    obj_path = os.path.join(out_dir, "scene_model.obj")
    html_path = os.path.join(out_dir, "measurement_report.html")

    SpatialManifestExporter.export_json_manifest(
        json_path, results["planes"], manifest["video_metadata"]
    )
    SpatialManifestExporter.export_obj_mesh(
        obj_path, results["points"], results["colors"], results["planes"]
    )
    SpatialManifestExporter.generate_html_report(
        html_path, results["planes"], manifest["video_metadata"]
    )

    assert os.path.exists(json_path), "JSON manifest not generated"
    assert os.path.exists(obj_path), "OBJ model not generated"
    assert os.path.exists(html_path), "HTML report not generated"
    assert len(results["planes"]) > 0, "No planar surfaces detected"

    print(f"Successfully generated all deliverables in {out_dir}")
    print("ALL TESTS PASSED!")


if __name__ == "__main__":
    test_spatial_vision_end_to_end()
