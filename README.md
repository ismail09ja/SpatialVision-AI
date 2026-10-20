# SpatialVision AI: Monocular 3D Spatial Intelligence & Surface Measurement Platform

**SpatialVision AI** is a Computer Vision and 3D Spatial Intelligence engine that automatically reconstructs three-dimensional scene geometry and computes precise physical surface areas (floors, walls, ceilings, countertops) from **ordinary monocular 2D smartphone video** without requiring specialized LiDAR, Time-of-Flight sensors, stereo rigs, or depth cameras.

---

## 🌟 Key Capabilities

- **Monocular 2D Walkthrough Ingestion**: Accepts standard handheld `.mp4` or `.mov` clips recorded on any consumer phone.
- **Laplacian Blur Rejection**: Automatically detects and drops motion-blurred frames to ensure metric reconstruction quality.
- **Metric Depth & Normal Estimation**: Reconstructs physical depth in metric meters ($Z$ in meters) and calculates surface normal orientation vectors.
- **Multi-View 3D Point Cloud Fusion**: Tracks camera trajectory using feature-based Essential Matrix decomposition and fuses frames into a voxel-downsampled 3D digital twin.
- **Planar RANSAC & Surface Decomposition**: Segments dominant architectural planes (floor, walls, ceiling) with normal orientation clustering and coplanar slice merging.
- **Exact Metric Surface Area Engine**: Projects 3D inliers onto orthonormal 2D plane coordinate frames and applies Green's / Shoelace theorem on boundary polygons to calculate physical area in $m^2$ and $sq\ ft$.
- **Scale Calibration & Verification**: Resolves monocular gauge freedom (scale ambiguity) using zero-shot geometric priors and an optional 1-point reference fine-tuning tool.
- **Interactive 3D Web Studio**: Rotate, zoom, and inspect the 3D digital twin with Plotly 3D and Streamlit.
- **Enterprise Deliverables**: Exports Wavefront `.obj` 3D meshes, structured JSON spatial manifests, and printable HTML/PDF measurement certificates.

---

## 📐 Mathematical Formulation

### 1. Camera Backprojection
Given estimated metric depth $Z(u, v)$ and camera intrinsic matrix $K$:
$$X = \frac{(u - c_x) Z}{f_x}, \quad Y = \frac{(v - c_y) Z}{f_y}, \quad Z = Z$$

### 2. Planar RANSAC Segmentation
Identifies dominant physical surfaces $ax + by + cz + d = 0$ with $\|(a, b, c)\| = 1$:
- **Floor**: $|n_y| > 0.75$, $Y > 0$
- **Ceiling**: $|n_y| > 0.75$, $Y \le 0$
- **Walls**: $|n_y| \le 0.40$ (oriented along $X$ or $Z$ axes)

### 3. Metric Polygon Surface Area (Shoelace Formula)
Points on each segmented 3D plane are projected onto its local 2D orthonormal coordinate system $(u, v)$:
$$\text{Area} = \frac{1}{2} \left| \sum_{k=0}^{M-1} (u_k v_{k+1} - u_{k+1} v_k) \right|$$

---

## 🚀 Quick Start

### 1. Run the Interactive Web Studio
```bash
# Recommended command (directly via Python):
python -m streamlit run src/ui/app.py

# Or on Windows, simply run:
run_app.bat
```
Open your browser at `http://localhost:8501`. You can upload a walkthrough video or use the built-in 5m × 4m benchmark room.

### 2. Run via Command Line
```bash
# Run on synthetic benchmark room with known ground truth
python main.py --generate-demo

# Run on a custom smartphone walkthrough video
python main.py --video path/to/my_walkthrough.mp4 --output-dir my_output
```

### 3. Run Automated Tests
```bash
python -u tests/test_pipeline.py
```

---

## 📁 Repository Structure

```
d:\ismail\
├── main.py                     # CLI entrypoint
├── README.md                   # Documentation and architectural guide
├── src/
│   ├── ingest/
│   │   ├── video_loader.py         # Frame extraction, Laplacian blur filter, camera intrinsics
│   │   └── synthetic_generator.py  # 3D textured benchmark room walkthrough generator
│   ├── depth/
│   │   └── metric_estimator.py     # Metric depth estimation and surface normals
│   ├── reconstruction/
│   │   └── point_cloud.py          # Camera tracking, voxel downsampling, 3D point cloud fusion
│   ├── geometry/
│   │   ├── planar_segmentation.py  # RANSAC plane fitting, coplanar merging, Shoelace area
│   │   └── scale_calibrator.py     # Scale anchor & 1-point reference calibration
│   ├── export/
│   │   └── spatial_manifest.py     # JSON manifest, OBJ mesh, HTML measurement certificates
│   └── ui/
│       └── app.py                  # Interactive Streamlit & Plotly 3D visualization studio
├── sample_data/                    # Sample videos and test outputs
└── tests/
    └── test_pipeline.py            # End-to-end verification test suite
```
