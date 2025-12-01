#!/usr/bin/env python3
"""
INCREMENTAL BIM RECONSTRUCTION WITH REGION GROWING WALL BBOXES
==============================================================
Uses region_growing_segmenter to generate PROPER 3D wall bounding boxes.

Usage:
    python incremental_reconstruction.py --input_dir clips/ --output_dir live_model/
"""

import numpy as np
import open3d as o3d
import json
import time
import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Dict
import logging
import gc


from region_growing_segmenter import ComprehensiveSegmenter

def remove_statistical_outliers(pcd: o3d.geometry.PointCloud, nb_neighbors=20, std_ratio=2.0):
    """
    Remove statistical outliers gently (keeps point cloud integrity).
    
    Args:
        pcd: Input point cloud
        nb_neighbors: Number of neighbors to analyze (20)
        std_ratio: Standard deviation ratio threshold (2.0 = remove points >2 stdev from mean)
    
    Returns:
        Cleaned point cloud, outlier mask
    """
    cl, ind = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    
    n_removed = len(pcd.points) - len(cl.points)
    logger.info(f"    Statistical filter: removed {n_removed} outliers")
    
    return cl, ind



logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

SCANNET_COLOR_MAP = {
    0: (0, 0, 0), 1: (174, 199, 232), 2: (152, 223, 138), 22: (255, 255, 150)
}
CLASS_NAMES = {0: "unclassified", 1: "wall", 2: "floor", 22: "ceiling"}

@dataclass
class TrackedPlane:
    plane_id: int
    normal: np.ndarray
    centroid: np.ndarray
    d: float
    inliers_count: int
    confidence: float
    last_seen: int
    classification: str
    covariance: np.ndarray
    color: np.ndarray
    semantic_class: int
    bbox_min: Optional[np.ndarray] = None
    bbox_max: Optional[np.ndarray] = None

@dataclass
class IterationResult:
    iteration: int
    timestamp: float
    planes: List[TrackedPlane]
    transform: np.ndarray
    metrics: Dict
    pcd_downsampled: o3d.geometry.PointCloud
    pcd_segmented: o3d.geometry.PointCloud

# ============================================================================
# PHASE 1: PER-CLIP PROCESSING
# ============================================================================

def process_clip(clip_path: str, iteration: int) -> IterationResult:
    logger.info(f"\n{'='*80}\nITERATION {iteration}: {Path(clip_path).name}\n{'='*80}")
    
    start_time = time.time()
    
    logger.info("Phase 1: Loading and segmenting...")
    pcd = o3d.io.read_point_cloud(str(clip_path))
    n_original = len(pcd.points)
    
    # Downsample
    pcd_down = pcd.voxel_down_sample(voxel_size=0.05)
    n_down = len(pcd_down.points)
    logger.info(f"  Downsampled: {n_original:,} → {n_down:,} points")
    
    # ===== STATISTICAL OUTLIER REMOVAL (GENTLE) =====
    logger.info("  Removing statistical outliers...")
    pcd_down, outlier_mask = remove_statistical_outliers(pcd_down)
    n_cleaned = len(pcd_down.points)
    n_removed = n_down - n_cleaned
    logger.info(f"  Outlier removal: {n_down:,} → {n_cleaned:,} points ({n_removed:,} removed)")
    # ================================================
    
    pcd_down.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
    )
    pcd_down.orient_normals_consistent_tangent_plane(30)
    
    predictions = segment_by_normals(pcd_down)
    
    pcd_segmented = o3d.geometry.PointCloud(pcd_down)
    pcd_segmented = apply_semantic_colors(pcd_segmented, predictions)
    
    planes = extract_planes(pcd_down, predictions, iteration)
    
    processing_time = time.time() - start_time
    logger.info(f"  ✓ Extracted {len(planes)} planes in {processing_time:.2f}s")
    
    del pcd
    gc.collect()
    
    return IterationResult(
        iteration=iteration, timestamp=start_time, planes=planes,
        transform=np.eye(4), metrics={'n_planes': len(planes), 'n_points': n_cleaned},
        pcd_downsampled=pcd_down, pcd_segmented=pcd_segmented
    )



def segment_by_normals(pcd):
    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)
    predictions = np.zeros(len(points), dtype=np.int32)
    
    horizontal_mask = np.abs(normals[:, 2]) > 0.85
    if horizontal_mask.sum() > 0:
        z_values = points[horizontal_mask, 2]
        z_median = np.median(z_values)
        floor_mask = horizontal_mask & (points[:, 2] < z_median + 0.5)
        predictions[floor_mask] = 2
        ceiling_mask = horizontal_mask & (points[:, 2] > z_median + 2.0)
        predictions[ceiling_mask] = 22
    
    vertical_mask = np.abs(normals[:, 2]) < 0.3
    predictions[vertical_mask] = 1
    
    return predictions

def apply_semantic_colors(pcd, predictions):
    colors = np.zeros((len(predictions), 3))
    for class_id in np.unique(predictions):
        mask = predictions == class_id
        color = np.array(SCANNET_COLOR_MAP.get(int(class_id), (128, 128, 128))) / 255.0
        colors[mask] = color
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd

def extract_planes(pcd, predictions, iteration):
    points = np.asarray(pcd.points)
    planes = []
    plane_id = 0
    
    floor_mask = predictions == 2
    if floor_mask.sum() > 1000:
        plane = fit_plane(pcd, points, floor_mask, 'floor', 2, plane_id, iteration)
        if plane:
            planes.append(plane)
            plane_id += 1
    
    ceiling_mask = predictions == 22
    if ceiling_mask.sum() > 1000:
        plane = fit_plane(pcd, points, ceiling_mask, 'ceiling', 22, plane_id, iteration)
        if plane:
            planes.append(plane)
            plane_id += 1
    
    wall_mask = predictions == 1
    if wall_mask.sum() > 500:
        wall_planes = fit_multiple_walls(pcd, points, wall_mask, plane_id, iteration)
        planes.extend(wall_planes)
    
    return planes

def fit_plane(pcd, points, mask, classification, semantic_class, plane_id, iteration):
    subset_pcd = pcd.select_by_index(np.where(mask)[0])
    plane_model, inliers = subset_pcd.segment_plane(
        distance_threshold=0.05, ransac_n=3, num_iterations=1000
    )
    
    if len(inliers) < 500:
        return None
    
    a, b, c, d = plane_model
    normal = np.array([a, b, c]) / np.linalg.norm([a, b, c])
    inlier_points = points[mask][inliers]
    
    bbox_min = np.min(inlier_points, axis=0)
    bbox_max = np.max(inlier_points, axis=0)
    
    return TrackedPlane(
        plane_id=plane_id, normal=normal, centroid=np.mean(inlier_points, axis=0),
        d=float(d), inliers_count=len(inliers), confidence=0.8,
        last_seen=iteration, classification=classification,
        covariance=np.eye(3) * 0.01,
        color=np.array(SCANNET_COLOR_MAP[semantic_class]) / 255.0,
        semantic_class=semantic_class,
        bbox_min=bbox_min, bbox_max=bbox_max
    )

def fit_multiple_walls(pcd, points, mask, start_plane_id, iteration):
    wall_pcd = pcd.select_by_index(np.where(mask)[0])
    remaining = o3d.geometry.PointCloud(wall_pcd)
    walls = []
    
    for i in range(5):
        if len(remaining.points) < 300:
            break
        
        plane_model, inliers = remaining.segment_plane(
            distance_threshold=0.05, ransac_n=3, num_iterations=500
        )
        
        if len(inliers) < 300:
            break
        
        a, b, c, d = plane_model
        normal = np.array([a, b, c]) / np.linalg.norm([a, b, c])
        inlier_points = np.asarray(remaining.points)[inliers]
        
        bbox_min = np.min(inlier_points, axis=0)
        bbox_max = np.max(inlier_points, axis=0)
        
        walls.append(TrackedPlane(
            plane_id=start_plane_id + i, normal=normal,
            centroid=np.mean(inlier_points, axis=0), d=float(d),
            inliers_count=len(inliers), confidence=0.7,
            last_seen=iteration, classification='wall',
            covariance=np.eye(3) * 0.01,
            color=np.array(SCANNET_COLOR_MAP[1]) / 255.0,
            semantic_class=1,
            bbox_min=bbox_min, bbox_max=bbox_max
        ))
        
        remaining = remaining.select_by_index(inliers, invert=True)
    
    return walls

# ============================================================================
# PHASE 2: REGISTRATION & MERGING
# ============================================================================

def register_to_global(clip_result, global_planes, global_pcd):
    logger.info("Phase 2: Registration & Merging")
    
    clip_floor = next((p for p in clip_result.planes if p.classification == 'floor'), None)
    global_floor = next((p for p in global_planes if p.classification == 'floor'), None)
    
    if not clip_floor or not global_floor:
        return np.eye(4)
    
    T = np.eye(4)
    T[2, 3] = global_floor.centroid[2] - clip_floor.centroid[2]
    xy_offset = np.clip(global_floor.centroid[:2] - clip_floor.centroid[:2], -3.0, 3.0)
    T[:2, 3] = xy_offset
    
    logger.info(f"  Translation: [{T[0,3]:.2f}, {T[1,3]:.2f}, {T[2,3]:.2f}]m")
    return T

def merge_planes(new_planes, global_planes, transform, iteration):
    transformed = []
    for plane in new_planes:
        normal_t = (transform[:3, :3] @ plane.normal)
        normal_t /= np.linalg.norm(normal_t)
        centroid_t = (transform @ np.append(plane.centroid, 1))[:3]
        
        plane.normal = normal_t
        plane.centroid = centroid_t
        plane.d = -np.dot(normal_t, centroid_t)
        plane.last_seen = iteration
        
        if plane.bbox_min is not None:
            plane.bbox_min = (transform @ np.append(plane.bbox_min, 1))[:3]
            plane.bbox_max = (transform @ np.append(plane.bbox_max, 1))[:3]
        
        transformed.append(plane)
    
    merged = global_planes + transformed
    for i, plane in enumerate(merged):
        plane.plane_id = i
    
    logger.info(f"  Total: {len(merged)} planes")
    return merged

# ============================================================================
# PHASE 3: REGION GROWING WALL REFINEMENT
# ============================================================================

def refine_walls_with_region_growing(global_pcd_raw, global_planes):
    """Use region growing segmenter to get PROPER wall bounding boxes."""
    logger.info("Phase 3: Region Growing Wall Refinement")
    
    try:
        segmenter = ComprehensiveSegmenter(debug=False)
        result = segmenter.segment(global_pcd_raw)
        
        logger.info(f"  Found {len(result.walls)} wall instances")
        
        # Keep floor/ceiling from RANSAC
        non_wall_planes = [p for p in global_planes if p.classification != 'wall']
        
        # Create TrackedPlanes from region growing walls
        wall_planes = []
        for i, wall in enumerate(result.walls):
            # Wall has boundary_line_2d, normal_2d, z_min, z_max, thickness
            # Convert to 3D bbox
            p1, p2 = wall.boundary_line_2d
            offset = wall.normal_2d * (wall.thickness / 2.0)
            
            # 8 corners of wall box
            c1 = np.array([p1[0] + offset[0], p1[1] + offset[1], wall.z_min])
            c2 = np.array([p2[0] + offset[0], p2[1] + offset[1], wall.z_min])
            c3 = np.array([p2[0] - offset[0], p2[1] - offset[1], wall.z_min])
            c4 = np.array([p1[0] - offset[0], p1[1] - offset[1], wall.z_min])
            c5 = np.array([p1[0] + offset[0], p1[1] + offset[1], wall.z_max])
            c6 = np.array([p2[0] + offset[0], p2[1] + offset[1], wall.z_max])
            c7 = np.array([p2[0] - offset[0], p2[1] - offset[1], wall.z_max])
            c8 = np.array([p1[0] - offset[0], p1[1] - offset[1], wall.z_max])
            
            all_corners = np.array([c1, c2, c3, c4, c5, c6, c7, c8])
            
            bbox_min = all_corners.min(axis=0)
            bbox_max = all_corners.max(axis=0)
            
            plane = TrackedPlane(
                plane_id=len(non_wall_planes) + i,
                normal=np.array([wall.normal_2d[0], wall.normal_2d[1], 0]),
                centroid=(bbox_min + bbox_max) / 2,
                d=0,
                inliers_count=len(wall.point_indices),
                confidence=0.9,
                last_seen=len(global_planes),
                classification='wall',
                covariance=np.eye(3) * 0.01,
                color=np.array(SCANNET_COLOR_MAP[1]) / 255.0,
                semantic_class=1,
                bbox_min=bbox_min,
                bbox_max=bbox_max
            )
            wall_planes.append(plane)
        
        refined_planes = non_wall_planes + wall_planes
        logger.info(f"  ✓ Refined: {len(refined_planes)} total planes")
        return refined_planes
        
    except Exception as e:
        logger.warning(f"  ⚠ Region growing failed: {e}")
        return global_planes

# ============================================================================
# PHASE 4: VISUALIZATION & EXPORT
# ============================================================================

def export_wall_bboxes_3d(global_planes, output_path):
    """Export wall bboxes as SOLID COLORED RECTANGLE FACES (visible!)."""
    
    all_points = []
    all_faces = []
    all_colors = []
    
    wall_count = 0
    for plane in global_planes:
        if plane.classification != 'wall' or plane.bbox_min is None:
            continue
        
        min_c = plane.bbox_min
        max_c = plane.bbox_max
        
        # 8 corners of bbox
        corners = np.array([
            [min_c[0], min_c[1], min_c[2]],  # 0
            [max_c[0], min_c[1], min_c[2]],  # 1
            [max_c[0], max_c[1], min_c[2]],  # 2
            [min_c[0], max_c[1], min_c[2]],  # 3
            [min_c[0], min_c[1], max_c[2]],  # 4
            [max_c[0], min_c[1], max_c[2]],  # 5
            [max_c[0], max_c[1], max_c[2]],  # 6
            [min_c[0], max_c[1], max_c[2]],  # 7
        ])
        
        base_idx = len(all_points)
        all_points.extend(corners)
        
        # Define 6 faces of the box (quads)
        faces_indices = [
            [0, 1, 2, 3],  # Bottom
            [4, 5, 6, 7],  # Top
            [0, 1, 5, 4],  # Front
            [2, 3, 7, 6],  # Back
            [0, 3, 7, 4],  # Left
            [1, 2, 6, 5],  # Right
        ]
        
        # Convert wall color to RGB
        rgb = (np.array(plane.color) * 255).astype(int)
        
        # Add faces with color
        for face in faces_indices:
            all_faces.append([4] + [base_idx + f for f in face])
            all_colors.append(rgb)
        
        wall_count += 1
    
    if wall_count == 0:
        logger.warning("  No walls to visualize")
        return
    
    logger.info(f"  Exporting {wall_count} wall bboxes ({wall_count * 6} faces)...")
    
    # Write PLY with faces and colors
    with open(output_path, 'w') as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(all_points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write(f"element face {len(all_faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        
        # Vertices
        for point in all_points:
            f.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f}\n")
        
        # Faces with colors
        for face, color in zip(all_faces, all_colors):
            f.write(f"{' '.join(map(str, face))} {color[0]} {color[1]} {color[2]}\n")
    
    logger.info(f"    ✓ Saved: {output_path.name}")



def export_results(global_planes, global_pcd_raw, global_pcd_seg, output_dir, iteration):
    logger.info("Phase 4: Export")
    
    iter_dir = output_dir / f"iteration_{iteration:03d}"
    iter_dir.mkdir(parents=True, exist_ok=True)
    
    o3d.io.write_point_cloud(str(iter_dir / "raw.ply"), global_pcd_raw)
    o3d.io.write_point_cloud(str(iter_dir / "segmented.ply"), global_pcd_seg)
    
    export_wall_bboxes_3d(global_planes, iter_dir / "wall_bboxes.ply")
    
    with open(iter_dir / "planes.json", 'w') as f:
        planes_data = []
        for p in global_planes:
            plane_dict = {
                'id': int(p.plane_id),
                'classification': p.classification,
                'normal': [float(x) for x in p.normal],
                'centroid': [float(x) for x in p.centroid],
                'inliers': int(p.inliers_count),
            }
            if p.bbox_min is not None:
                plane_dict['bbox'] = {
                    'min': [float(x) for x in p.bbox_min],
                    'max': [float(x) for x in p.bbox_max]
                }
            planes_data.append(plane_dict)
        json.dump(planes_data, f, indent=2)
    
    logger.info(f"  ✓ Iteration {iteration}: {len(global_planes)} planes")

# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', required=True)
    parser.add_argument('--output_dir', default='live_model')
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    clips = sorted(input_dir.glob('clip_*.ply'))
    if not clips:
        logger.error(f"No clips in {input_dir}")
        return 1
    
    logger.info(f"\n{'='*80}\nINCREMENTAL BIM WITH REGION GROWING WALLS\n{'='*80}\nClips: {len(clips)}\n")
    
    global_planes = []
    global_pcd_raw = o3d.geometry.PointCloud()
    global_pcd_seg = o3d.geometry.PointCloud()
    
    for iteration, clip_path in enumerate(clips, 1):
        try:
            clip_result = process_clip(str(clip_path), iteration)
            
            if global_planes:
                T = register_to_global(clip_result, global_planes, global_pcd_raw)
            else:
                T = np.eye(4)
            
            clip_result.pcd_downsampled.transform(T)
            clip_result.pcd_segmented.transform(T)
            
            global_pcd_raw += clip_result.pcd_downsampled
            global_pcd_seg += clip_result.pcd_segmented
            global_planes = merge_planes(clip_result.planes, global_planes, T, iteration)
            
            # REGION GROWING REFINEMENT
            global_planes = refine_walls_with_region_growing(global_pcd_raw, global_planes)
            
            export_results(global_planes, global_pcd_raw, global_pcd_seg, output_dir, iteration)
            logger.info(f"\n✓ Iteration {iteration} complete\n")
            
        except Exception as e:
            logger.error(f"Error: {e}")
            import traceback
            traceback.print_exc()
    
    logger.info(f"\n{'='*80}\n✓ COMPLETE\n{'='*80}\n")

if __name__ == '__main__':
    exit(main())

