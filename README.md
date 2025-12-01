# Hybrid BIM Reconstruction Pipeline

## Architecture Overview

This project implements a comprehensive pipeline for reconstructing Building Information Models (BIM) from point cloud data. The system combines incremental reconstruction with AI-powered segmentation and 2D floor plan extraction.

---

## System Architecture

```
Point Cloud Scans (PLY files)
         ↓
[INCREMENTAL APPROACH]
         ↓
ICP Registration (Point-to-Plane)
         ↓
Preprocessing (3-Phase Vertical Filtering)
         ↓
Advanced RANSAC Detection
  - Iterative Plane Detection
  - DBSCAN Clustering (UV coords)
  - Multi-Stage Merging
         ↓
Wall Refinement (5 Stages)
         ↓
Room Extraction
         ↓
IFC Export (IfcWall + IfcSpace)
         ↓
[FINAL STEP: SONATA AI]
         ↓
Semantic Classification
  - ScanNet-20 Classes
  - Color-Coded Output
```

---

## Core Components

### 1. **Incremental BIM Reconstruction** (`hybrid_bim_reconstructor.py`)
Real-time reconstruction from sequential point cloud scans with intelligent batch processing.

**Batch Scan Processing:**
The system processes point cloud scans incrementally, allowing for efficient reconstruction without loading all data at once. The `--update_frequency` parameter controls reconstruction frequency:

- **`--update_frequency 1`** - Process every scan (most accurate, slower)
- **`--update_frequency 3`** - Process every 3rd scan (3x faster, recommended for large datasets)
- **`--update_frequency 5`** - Process every 5th scan (5x faster, less detail)

**How it works:**
1. **All scans are registered** - Every scan is loaded, downsampled, and ICP-registered to the global point cloud
2. **Selective segmentation** - Wall detection (RANSAC/DBSCAN/refinement) only runs every Nth scan (where N = `update_frequency` value)
3. **Cumulative updates** - Each segmentation uses the accumulated point cloud from all processed scans
4. **Final processing** - The last scan always triggers full reconstruction regardless of frequency

**Note:** Current outputs in this repository were generated with `--update_frequency 1` (processing every single scan).

**Example:** With 12 scans and `update_frequency=3`:
- Scans 1-12: All loaded and registered into global point cloud
- Segmentation runs on: Scan 3, Scan 6, Scan 9, Scan 12 (final)
- Result: 4 IFC models instead of 12, with same accuracy as processing all

**Pipeline:**
1. **ICP Registration** - Align new scans to global coordinate system (every scan)
2. **Preprocessing** - 3-phase vertical filtering to isolate wall points (every scan)
3. **Advanced RANSAC Plane Detection** - Iterative vertical wall plane detection with adaptive thresholds (every Nth scan)
4. **DBSCAN Clustering** - Cluster points on each plane in UV coordinates (every Nth scan)
5. **Multi-Stage Merging** - In-plane, cross-plane, and global merging of wall segments (every Nth scan)
6. **Wall Refinement** - Co-planar merging, height consensus, floor anchoring (every Nth scan)
7. **Room Extraction** - Corridor detection using long wall analysis (every Nth scan)
8. **IFC Export** - Generate IfcWall and IfcSpace entities (every Nth scan)
9. **Sonata AI Segmentation** - Final semantic classification of entire scene (final step only)

**Key Parameters:**
- Voxel downsampling: 5cm
- ICP method: Point-to-plane
- **Advanced RANSAC:**
  - Distance threshold: 3cm
  - Iterations: 1200 (adaptive)
  - Min plane inliers: 1200 (adaptive from 2000)
  - Max planes: 80 (increased from 50)
  - Max wall tilt: 10° from vertical
  - Max failed attempts: 10 consecutive
- **DBSCAN (UV Coordinates):**
  - eps: 0.20m
  - min_samples: 15
  - min_cluster_points: 200
- **Multi-Stage Merging:**
  - In-plane gap: 0.30m
  - Cross-plane angle: 60°
  - Parallel distance: 0.40m
  - UV overlap: 0.40m
- Min wall length: 0.4m
- Min wall height: 1.2m
- **Sonata AI (Final Step):**
  - Subsample distance: 1cm
  - Normal estimation: KNN=20
  - ScanNet-20 classification

**Usage:**
```bash
# Process every scan (maximum detail, slower)
python hybrid_bim_reconstructor.py \
  --batch_dir ./point_clouds \
  --output_dir ./output \
  --update_frequency 1

# Process every 3rd scan (recommended for large datasets)
python hybrid_bim_reconstructor.py \
  --batch_dir ./point_clouds \
  --output_dir ./output \
  --update_frequency 3
```

**Outputs:**
- `output/ifc/model_FINAL.ifc` - Final IFC model
- `output/point_clouds/global_vert_iter_*.ply` - Merged point clouds
- `output/metadata/walls_iter_*.json` - Wall metadata per iteration
- `output/bounding_boxes/visualization_3d.png` - 3D RANSAC visualization
- `output/bounding_boxes/visualization_2d_top.png` - 2D top-view visualization
- `output/bounding_boxes/wall_summary.txt` - Wall detection summary
- `output/sonata_classification/semantic_classification.ply` - AI-classified point cloud (final)
- `output/sonata_classification/class_legend.txt` - ScanNet-20 class mapping

---

### 2. **Advanced RANSAC Wall Detection** (`advanced_ransac_detector.py`)
State-of-the-art wall detection using iterative RANSAC with multi-stage merging.

**Algorithm:**
1. **Iterative RANSAC** - Detect vertical planes with adaptive thresholds
   - Stop after 10 consecutive failed detections
   - Accept planes within 10° of vertical
   - Allow up to 80 planes (for long corridors)
2. **DBSCAN Clustering** - Cluster points per plane in UV coordinates
   - Project to 2D plane-local coordinates
   - eps: 20cm clustering radius
   - min_samples: 15 points
3. **In-Plane Merging** - Merge clusters on same RANSAC plane
   - Check UV overlap and gap distance
   - Iterative merging until convergence
4. **Cross-Plane Merging** - Merge parallel walls from different planes
   - Check normal similarity (60° threshold)
   - Check parallel distance (40cm threshold)
   - Check UV overlap (40cm threshold)
5. **WallSegment Conversion** - Create hybrid_config.WallSegment objects
   - Calculate Manhattan orientation
   - Estimate thickness from perpendicular spread
   - Validate min length/height

**Key Features:**
- Adaptive detection (doesn't stop after first failure)
- UV coordinate projection for accurate clustering
- Multi-stage merging (in-plane → cross-plane → global)
- Handles long corridors and complex layouts
- Direct integration with hybrid pipeline

**Parameters (in WallSegmentationConfig):**
```python
ransac_dist_thresh: 0.03m
ransac_num_iters: 1200
min_plane_inliers: 1200
max_planes: 80
max_failed_in_row: 10
dbscan_eps: 0.20m
merge_gap_uv: 0.30m
angle_merge_max_deg: 60.0
merge_parallel_dist: 0.40m
```

---

### 3. **Sonata AI Post-Processor** (`sonata_postprocessor.py`)
Final semantic segmentation using Sonata AI (ScanNet-20 classification).

**Pipeline:**
1. **Subsampling** - Reduce to 1cm spacing for AI inference
2. **Normal Computation** - Vectorized covariance-based normals
3. **Sonata Inference** - Deep learning semantic classification
4. **Color Mapping** - Apply ScanNet-20 color scheme
5. **Export** - Save classified point cloud and metadata

**ScanNet-20 Classes:**
- 0: Wall (174, 199, 232)
- 1: Floor (152, 223, 138)
- 2: Cabinet, 3: Bed, 4: Chair, 5: Sofa, 6: Table
- 7: Door, 8: Window, 9: Bookshelf, 10: Picture
- 11: Counter, 12: Desk, 13: Curtain
- 14: Refrigerator, 15: Shower Curtain
- 16: Toilet, 17: Sink, 18: Bathtub, 19: Other Furniture

**Integration:**
- Runs automatically as final step in reconstruction
- Uses final merged `global_raw` point cloud
- Configurable via `OutputConfig.enable_sonata_postprocessing`
- Requires GPU (CUDA) for optimal performance

**Outputs:**
- `semantic_classification.ply` - Color-coded point cloud
- `classification.npy` - Class labels array
- `class_legend.txt` - Class mapping reference
- `coordinates.npy`, `colors.npy`, `normals.npy` - Raw data

---

### 4. **2D Histogram Extraction** (`extract_walls_2d_ransac.py`)
**DEPRECATED** - Replaced by Advanced RANSAC detector
Extracts walls using histogram-based peak detection (**Note:** Despite the filename, this does NOT use RANSAC).

**Algorithm:**
1. **Projection** - Project 3D points to 2D (XY plane)
2. **Histogram Analysis** - Bin points along X and Y axes (500 bins)
3. **Gaussian Smoothing** - Smooth histogram (sigma=2)
4. **Peak Detection** - `scipy.signal.find_peaks` (height=100, distance=8)
5. **Wall Assignment** - Group points within 20cm of each peak
6. **Processing Pipeline:**
   - Parallel alignment (DBSCAN, eps=0.60m)
   - Collinear merging (position_tol=0.50m, gap_tol=4.0m)
   - Grid snapping (5cm grid)
   - Final merge pass

**Parameters:**
- Histogram bins: 500
- Peak height: 100 points
- Peak distance: 8 bins
- Gaussian sigma: 2
- Wall tolerance: 20cm (0.20m)
- Grid size: 5cm (0.05m)

**Usage:**
```bash
python extract_walls_2d_ransac.py \
  input.ply \
  output_dir
```

**Outputs:**
- `output_dir/ifc/model_2d_ransac.ifc` - Wall geometry
- `output_dir/walls_2d_ransac.json` - Wall metadata
- `output_clips/walls_2d_ransac.png` - Visualization

---

### 3. **Floor Plan Extraction** (`extract_floorplan_2d.py`)
Architectural floor plan extraction from point cloud density.

**Pipeline:**
1. **Occupancy Grid** - Rasterize points to 5cm grid
2. **Morphological Operations:**
   - Dilation (3x3 kernel, 2 iterations)
   - Closing (5x5 kernel, 2 iterations)
3. **Edge Detection** - Canny edge detector (threshold 50-150)
4. **Skeletonization** - Thin edges to single-pixel lines
5. **Hough Line Detection:**
   - rho: 1 pixel
   - theta: 1 degree
   - threshold: 20 votes
   - min length: 0.5m
   - max gap: 0.3m
6. **Manhattan Snapping** - Align to horizontal/vertical (±15°)
7. **Merging** - Combine collinear segments (tol=0.20m, gap=1.0m)
8. **Extrusion** - Create 3D walls using floor/ceiling heights

**Usage:**
```bash
python extract_floorplan_2d.py \
  walls_only_ai_segmented.ply \
  output_dir \
  0.05  # grid resolution
```

**Outputs:**
- `output_dir/floor_plan_extraction.png` - 3-panel visualization
- `output_dir/floor_plan.json` - Wall coordinates + heights
- `output_dir/ifc/model_floorplan.ifc` - 3D model

**Visualization Panels:**
1. Occupancy Grid (point density heatmap)
2. Edge Skeleton (detected wall boundaries)
3. Extracted Floor Plan (vectorized walls)

---

### 4. **Parameter Optimization** (`optimize_2d_extraction.py`)
Automated parameter sweep to find optimal extraction settings.

**Tested Configurations:**
1. **Baseline** - Default parameters
2. **Aggressive Merge** - Wider tolerances (align=0.8m, gap=6m)
3. **Fine Detection** - More bins, lower thresholds
4. **Coarse Grid** - 10cm grid snapping
5. **Very Aggressive** - Maximum merging (best for clean layouts)
6. **Conservative** - Minimal merging (preserves detail)

**Metrics:**
- Total wall count
- X-aligned vs Y-aligned distribution
- Wall length statistics
- Visual comparison

**Usage:**
```bash
python optimize_2d_extraction.py \
  input.ply \
  output_dir
```

**Outputs:**
- `output_dir/parameter_sweep/*.png` - Visualizations for each config
- `output_dir/parameter_sweep/summary.json` - Comparison table

---

### 5. **3D Bounding Box Visualization** (`visualize_wall_bounding_boxes.py`)
Creates axis-aligned bounding boxes around wall segments.

**Features:**
- Extracts wall boundaries using aggressive parameters
- Creates 3D boxes with 20cm thickness
- Color coding: Blue (X-aligned), Red (Y-aligned)
- Interactive Open3D viewer
- 2D floor plan with box overlays

**Usage:**
```bash
python visualize_wall_bounding_boxes.py \
  walls_only_ai_segmented.ply \
  output_dir
```

**Outputs:**
- `output_dir/wall_boundaries_with_boxes.png` - 2D visualization
- `output_dir/wall_boundaries.json` - Box metadata

---

## Data Flow

### Input Data Structures

**Point Cloud Files (PLY):**
```
Points: X, Y, Z coordinates
Colors: RGB values (optional)
Normals: Surface normals (optional)
```

**AI Segmentation Output:**
```
merged_semantic_classification.ply - Color-coded by class
class_legend.txt - Class ID to RGB mapping
```

### Output Data Structures

**Wall Metadata (JSON):**
```json
{
  "id": 0,
  "type": "X-aligned",
  "position": 45.2,
  "start": 10.5,
  "end": 25.8,
  "length": 15.3,
  "points": 12543
}
```

**IFC Files:**
- Schema: IFC4
- Entities: IfcWall, IfcSpace, IfcBuildingStorey
- Geometry: ExtrudedAreaSolid (rectangle profile)

---

## Processing Workflows

### Workflow 1: Real-time Incremental Reconstruction
**Use Case:** Live scanning with immediate feedback

```bash
# Process scans incrementally
python hybrid_bim_reconstructor.py \
  --batch_dir ./scans \
  --output_dir ./output_incremental \
  --update_frequency 1

# Result: model_FINAL.ifc with walls + rooms
```

### Workflow 2: 2D Histogram Extraction
**Use Case:** Clean wall geometry from merged point cloud

```bash
# Run 2D extraction on merged cloud
python extract_walls_2d_ransac.py \
  output_incremental/point_clouds/global_vert_iter_007.ply \
  output_2d

# Result: model_2d_ransac.ifc with clean wall geometry
```

### Workflow 3: Floor Plan Extraction
**Use Case:** Architectural-style floor plans

```bash
# Extract floor plan from merged point cloud
python extract_floorplan_2d.py \
  output_incremental/point_clouds/global_vert_iter_007.ply \
  output_floorplan \
  0.05

# Result: floor_plan_extraction.png + model_floorplan.ifc
```

### Workflow 4: Parameter Optimization
**Use Case:** Find best settings for dataset

```bash
# Test multiple parameter combinations
python optimize_2d_extraction.py \
  output_incremental/point_clouds/global_vert_iter_007.ply \
  output_dir

# Review: output_dir/parameter_sweep/*.png
# Select best config and update scripts
```

---

## Key Technologies

- **Open3D 0.13+** - Point cloud processing, ICP, visualization
- **NumPy** - Array operations, geometry calculations
- **SciPy** - Peak detection (signal.find_peaks)
- **Scikit-learn** - DBSCAN clustering
- **Scikit-image** - Morphological operations, skeletonization
- **OpenCV** - Image processing, edge detection, Hough transform
- **Shapely** - 2D geometry operations, line merging
- **IfcOpenShell** - IFC file creation and manipulation
- **Matplotlib** - Visualization, floor plan rendering

---

## Performance Characteristics

### Dataset Comparison

| Dataset | Scans | Points | Walls (Incr.) | Walls (2D) | Rooms | Time |
|---------|-------|--------|---------------|------------|-------|------|
| 4th Floor Corridor | 7 | 1.03M | 53 | 39 | 5 | ~3.5 min |
| Building 2, 2nd Floor | 12 | 2.20M | 31 | 31 | 13 | ~8.5 min |
| AI Segmented (4th) | 1 | 0.64M | - | 30-34 | - | ~10 sec |

### Quality Metrics

**ICP Registration:**
- Fitness: 0.59-0.99 (higher = better overlap)
- RMSE: 0.03-0.10m (lower = better alignment)

**Wall Detection:**
- Incremental: 71-73% reduction after refinement
- 2D Extraction: 0% reduction (clean from start)
- Floor Plan: 129 walls from morphological ops

**Geometry Quality:**
- Grid snapping: 5-10cm precision
- Manhattan alignment: ±10-15° tolerance
- Wall thickness: 20cm (standard)

---

## Best Practices

### 1. **During Live Scanning**
- Use incremental approach for real-time feedback
- Monitor ICP fitness (should be > 0.7)
- Check for scan overlap (minimum 30%)

### 2. **For Final Deliverables**
- Run AI segmentation if available
- Use 2D extraction on merged cloud
- Apply parameter optimization
- Choose "very_aggressive" config for clean results

### 3. **Quality Control**
- Visual inspection of point cloud registration
- Compare incremental vs 2D wall counts
- Verify room boundaries match floor plan
- Check wall heights against known dimensions

### 4. **File Organization**
```
project/
├── raw_scans/          # Original PLY files
├── sonata_output/      # AI segmentation results
├── output_incremental/ # Real-time reconstruction
├── output_2d/          # 2D extraction results
└── final_deliverable/  # Production IFC models
```

---

## Configuration Files

### `hybrid_config.py`
```python
# ICP parameters
ICP_VOXEL_SIZE = 0.05
ICP_MAX_CORRESPONDENCE = 0.20

# Wall detection
DBSCAN_EPS = 0.20
MIN_WALL_LENGTH = 0.4
MIN_WALL_HEIGHT = 1.2

# Grid resolution
WALL_POSITION_BINS = 500
```

### Command Line Arguments

**hybrid_bim_reconstructor.py:**
- `--batch_dir`: Input directory with PLY files (sorted alphabetically)
- `--output_dir`: Output directory for results
- `--update_frequency`: Process every N scans (default: 1)
  - `1` = Process every scan (maximum accuracy)
  - `3` = Process every 3rd scan (recommended for large datasets)
  - Higher values = Faster processing but fewer intermediate outputs
  - **Note:** All scans are registered; only segmentation is skipped on intermediate scans

**extract_walls_2d_ransac.py:**
- Arg 1: Input PLY path
- Arg 2: Output directory

**extract_floorplan_2d.py:**
- Arg 1: Input PLY path
- Arg 2: Output directory
- Arg 3: Grid resolution (default: 0.05)

---

## Troubleshooting

### Common Issues

**1. Memory Errors**
- Reduce voxel size for downsampling
- Process fewer scans at once
- Use 2D extraction instead of incremental

**2. Poor ICP Registration**
- Check scan overlap (need > 30%)
- Adjust ICP max correspondence distance
- Verify point cloud normals

**3. Fragmented Walls**
- Increase gap tolerance in merging
- Use "aggressive_merge" parameters
- Try floor plan extraction instead

**4. Missing Walls**
- Check AI segmentation quality
- Reduce peak detection thresholds
- Verify floor/ceiling height filtering

**5. Too Many Walls**
- Increase peak height threshold
- Use stricter merging tolerances
- Apply "very_aggressive" config

---

## Future Enhancements

- [ ] Automatic door/window detection from AI classes
- [ ] Room labeling using spatial analysis
- [ ] Ceiling/floor slab extraction
- [ ] Multi-story building support
- [ ] MEP (mechanical/electrical/plumbing) integration
- [ ] Texture mapping from RGB data
- [ ] Ground truth comparison metrics
- [ ] Web-based visualization interface

---

## References

- **IFC Schema**: https://standards.buildingsmart.org/IFC/RELEASE/IFC4/
- **Open3D Documentation**: http://www.open3d.org/docs/
- **ScanNet Dataset**: http://www.scan-net.org/
- **Sonata AI**: AI-powered point cloud segmentation

---

## License & Credits

Developed for hybrid BIM reconstruction research.
Combines incremental registration, AI segmentation, and floor plan extraction techniques.
