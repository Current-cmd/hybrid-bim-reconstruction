#!/usr/bin/env python3
"""
Advanced RANSAC Wall Detection Module
======================================
Integrates sophisticated wall detection from ransac.py into hybrid pipeline.

Features:
- Adaptive iterative RANSAC with vertical plane detection
- DBSCAN clustering in UV plane coordinates
- Multi-stage merging (in-plane, cross-plane, global)
- Parallel wall detection and merging
- Outputs WallSegment objects compatible with hybrid_config.py

Based on: ransac.py advanced implementation
Author: HybridBIM System (Refactored)
Date: 2025-12-01
"""

import numpy as np
import open3d as o3d
from sklearn.cluster import DBSCAN
from itertools import combinations
from typing import List, Tuple, Optional
import logging

from hybrid_config import WallSegmentationConfig, WallSegment

logger = logging.getLogger(__name__)

VERTICAL_AXIS = np.array([0.0, 0.0, 1.0])


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def angle_with_axis(normal: np.ndarray, axis: np.ndarray) -> float:
    """Return angle in degrees between plane normal and a reference axis."""
    normal = normal / np.linalg.norm(normal)
    axis = axis / np.linalg.norm(axis)
    cosang = np.clip(np.dot(normal, axis), -1.0, 1.0)
    return np.degrees(np.arccos(cosang))


def orthonormal_basis_from_normal(n: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Given a normal n, return two orthonormal vectors u,v on the plane."""
    n = n / np.linalg.norm(n)
    if abs(n[0]) < 0.9:
        a = np.array([1.0, 0.0, 0.0])
    else:
        a = np.array([0.0, 1.0, 0.0])
    u = a - np.dot(a, n) * n
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return u, v


def project_points_to_plane_uv(points: np.ndarray, origin: np.ndarray, 
                               normal: np.ndarray) -> np.ndarray:
    """
    Project 3D points (N,3) to 2D (N,2) in the plane's local coordinates.
    """
    u, v = orthonormal_basis_from_normal(normal)
    rel = points - origin
    u_coords = rel @ u
    v_coords = rel @ v
    return np.vstack([u_coords, v_coords]).T


def bounding_box_uv(points: np.ndarray, plane_model: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Compute min/max in local (u,v) coordinates for a set of points.
    Returns (u_min, u_max, v_min, v_max)
    """
    a, b, c, d = plane_model
    normal = np.array([a, b, c], dtype=float)
    normal = normal / np.linalg.norm(normal)
    centroid = points.mean(axis=0)
    uv = project_points_to_plane_uv(points, centroid, normal)
    
    u_min, v_min = uv.min(axis=0)
    u_max, v_max = uv.max(axis=0)
    return u_min, u_max, v_min, v_max


def plane_normal_and_offset(plane_model: np.ndarray) -> Tuple[np.ndarray, float]:
    """Extract normalized normal and offset from plane model."""
    a, b, c, d = plane_model
    n = np.array([a, b, c], dtype=float)
    norm = np.linalg.norm(n)
    if norm == 0:
        norm = 1.0
    n /= norm
    d /= norm
    return n, d


# ============================================================================
# ADVANCED RANSAC DETECTOR CLASS
# ============================================================================

class AdvancedRANSACDetector:
    """
    Advanced RANSAC-based wall detector with multi-stage merging.
    """
    
    def __init__(self, config: WallSegmentationConfig):
        """
        Initialize detector with configuration.
        
        Args:
            config: WallSegmentationConfig instance
        """
        self.config = config
        logger.info("AdvancedRANSACDetector initialized")
    
    # ========================================================================
    # STAGE 1: ITERATIVE RANSAC PLANE DETECTION
    # ========================================================================
    
    def iterative_ransac_vertical_planes(self, pcd: o3d.geometry.PointCloud) -> List[Tuple[np.ndarray, o3d.geometry.PointCloud]]:
        """
        Iterative RANSAC to extract vertical wall planes.
        
        Args:
            pcd: Input point cloud (preprocessed wall points)
            
        Returns:
            List of (plane_model, plane_pcd) tuples
        """
        logger.info("Starting iterative RANSAC for vertical planes...")
        planes = []
        remaining = pcd
        
        failed_in_row = 0
        plane_idx = 0
        
        while (
            len(remaining.points) >= self.config.min_plane_inliers
            and len(planes) < self.config.max_planes
            and failed_in_row < self.config.max_failed_in_row
        ):
            plane_idx += 1
            plane_model, inliers = remaining.segment_plane(
                distance_threshold=self.config.ransac_dist_thresh,
                ransac_n=self.config.ransac_n,
                num_iterations=self.config.ransac_num_iters
            )
            
            a, b, c, d = plane_model
            normal = np.array([a, b, c], dtype=float)
            angle_deg = angle_with_axis(normal, VERTICAL_AXIS)
            
            # Check if plane is vertical (angle close to 90°)
            if angle_deg >= (90 - self.config.max_wall_tilt_deg) and len(inliers) >= self.config.min_plane_inliers:
                # Accept as wall
                plane_pcd = remaining.select_by_index(inliers)
                planes.append((plane_model, plane_pcd))
                remaining = remaining.select_by_index(inliers, invert=True)
                failed_in_row = 0  # Reset failure counter
                
                logger.debug(f"  Plane {plane_idx}: ACCEPTED ({len(plane_pcd.points):,} pts, "
                           f"angle={angle_deg:.2f}°). Remaining: {len(remaining.points):,}")
            else:
                # Reject but keep searching
                remaining = remaining.select_by_index(inliers, invert=True)
                failed_in_row += 1
                logger.debug(f"  Plane {plane_idx}: REJECTED (angle={angle_deg:.2f}°, "
                           f"inliers={len(inliers)}). Failed in row: {failed_in_row}")
        
        logger.info(f"Found {len(planes)} vertical planes")
        return planes
    
    # ========================================================================
    # STAGE 2: DBSCAN CLUSTERING PER PLANE
    # ========================================================================
    
    def dbscan_clusters_in_plane(self, plane_pcd: o3d.geometry.PointCloud, 
                                 plane_model: np.ndarray, 
                                 plane_index: int) -> List[o3d.geometry.PointCloud]:
        """
        Cluster points in a single plane using DBSCAN in UV coordinates.
        
        Args:
            plane_pcd: Points on the plane
            plane_model: Plane equation coefficients
            plane_index: Index for logging
            
        Returns:
            List of clustered point clouds
        """
        pts = np.asarray(plane_pcd.points)
        a, b, c, d = plane_model
        normal = np.array([a, b, c], dtype=float)
        normal = normal / np.linalg.norm(normal)
        
        # Project to UV coordinates
        centroid = pts.mean(axis=0)
        uv = project_points_to_plane_uv(pts, centroid, normal)
        
        # DBSCAN clustering
        db = DBSCAN(eps=self.config.dbscan_eps, min_samples=self.config.dbscan_min_samples)
        labels = db.fit_predict(uv)
        
        clusters = []
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        logger.debug(f"  Plane {plane_index}: DBSCAN found {n_clusters} clusters")
        
        for lbl in set(labels):
            if lbl == -1:  # Skip noise
                continue
            mask = (labels == lbl)
            cluster_pts = pts[mask]
            
            if len(cluster_pts) < self.config.min_cluster_points:
                continue
                
            cluster_pcd = o3d.geometry.PointCloud()
            cluster_pcd.points = o3d.utility.Vector3dVector(cluster_pts)
            clusters.append(cluster_pcd)
        
        logger.debug(f"  Plane {plane_index}: kept {len(clusters)} clusters after size filter")
        return clusters
    
    # ========================================================================
    # STAGE 3: IN-PLANE MERGING
    # ========================================================================
    
    def clusters_are_mergeable_2d(self, pts_a: np.ndarray, pts_b: np.ndarray,
                                  plane_model: np.ndarray) -> bool:
        """
        Check if two clusters in the same plane are close enough in UV to merge.
        """
        umin_a, umax_a, vmin_a, vmax_a = bounding_box_uv(pts_a, plane_model)
        umin_b, umax_b, vmin_b, vmax_b = bounding_box_uv(pts_b, plane_model)
        
        # Check overlap in v dimension
        overlap_v = not (vmax_a < vmin_b or vmax_b < vmin_a)
        if not overlap_v:
            return False
        
        # Check gap in u dimension
        gap_u1 = max(0.0, umin_b - umax_a)
        gap_u2 = max(0.0, umin_a - umax_b)
        gap_u = min(gap_u1, gap_u2)
        
        return gap_u <= self.config.merge_gap_uv
    
    def merge_clusters_in_plane(self, clusters: List[o3d.geometry.PointCloud],
                                plane_model: np.ndarray) -> List[o3d.geometry.PointCloud]:
        """
        Merge clusters in the same plane that are close along wall direction.
        """
        merged = list(clusters)
        changed = True
        
        while changed:
            changed = False
            new_merged = []
            used = set()
            
            for i, j in combinations(range(len(merged)), 2):
                if i in used or j in used:
                    continue
                
                pts_i = np.asarray(merged[i].points)
                pts_j = np.asarray(merged[j].points)
                
                if self.clusters_are_mergeable_2d(pts_i, pts_j, plane_model):
                    comb = o3d.geometry.PointCloud()
                    comb.points = o3d.utility.Vector3dVector(np.vstack([pts_i, pts_j]))
                    used.add(i)
                    used.add(j)
                    new_merged.append(comb)
                    changed = True
            
            # Add unused clusters
            for idx, c in enumerate(merged):
                if idx not in used:
                    new_merged.append(c)
            
            merged = new_merged
        
        logger.debug(f"  After in-plane merging: {len(merged)} segments")
        return merged
    
    # ========================================================================
    # STAGE 4: CROSS-PLANE MERGING
    # ========================================================================
    
    def planes_are_mergeable_global(self, pm_a: np.ndarray, pm_b: np.ndarray,
                                    seg_a_pts: np.ndarray, seg_b_pts: np.ndarray) -> bool:
        """
        Decide if two wall segments can be merged (parallel walls, similar normals).
        """
        n_a, d_a = plane_normal_and_offset(pm_a)
        n_b, d_b = plane_normal_and_offset(pm_b)
        
        # Check angle between normals
        angle = angle_with_axis(n_a, n_b)
        if angle > self.config.angle_merge_max_deg:
            return False
        
        # Check parallel distance
        dist_planes = abs(d_a - d_b)
        if dist_planes > self.config.merge_parallel_dist:
            return False
        
        # Check overlap in UV on plane A
        umin_a, umax_a, vmin_a, vmax_a = bounding_box_uv(seg_a_pts, pm_a)
        umin_b, umax_b, vmin_b, vmax_b = bounding_box_uv(seg_b_pts, pm_a)
        
        # Check v overlap
        overlap_v = not (vmax_a < vmin_b or vmax_b < vmin_a)
        if not overlap_v:
            return False
        
        # Check u gap/overlap
        gap_u1 = max(0.0, umin_b - umax_a)
        gap_u2 = max(0.0, umin_a - umax_b)
        gap_u = min(gap_u1, gap_u2)
        
        return gap_u <= self.config.merge_overlap_uv
    
    def final_merge_across_planes(self, segments: List[o3d.geometry.PointCloud],
                                  segment_plane_models: List[np.ndarray]) -> Tuple[List[o3d.geometry.PointCloud], List[np.ndarray]]:
        """
        Final global merging of wall segments across different planes.
        """
        logger.info("Starting final global merging...")
        merged_segments = list(segments)
        merged_plane_models = list(segment_plane_models)
        
        changed = True
        while changed:
            changed = False
            new_segments = []
            new_plane_models = []
            used = set()
            
            for i, j in combinations(range(len(merged_segments)), 2):
                if i in used or j in used:
                    continue
                
                seg_a = merged_segments[i]
                seg_b = merged_segments[j]
                pm_a = merged_plane_models[i]
                pm_b = merged_plane_models[j]
                
                pts_a = np.asarray(seg_a.points)
                pts_b = np.asarray(seg_b.points)
                
                if self.planes_are_mergeable_global(pm_a, pm_b, pts_a, pts_b):
                    comb = o3d.geometry.PointCloud()
                    comb.points = o3d.utility.Vector3dVector(np.vstack([pts_a, pts_b]))
                    used.add(i)
                    used.add(j)
                    new_segments.append(comb)
                    new_plane_models.append(pm_a)  # Keep first plane model
                    changed = True
            
            for idx, (seg, pm) in enumerate(zip(merged_segments, merged_plane_models)):
                if idx not in used:
                    new_segments.append(seg)
                    new_plane_models.append(pm)
            
            merged_segments = new_segments
            merged_plane_models = new_plane_models
        
        logger.info(f"After final global merging: {len(merged_segments)} walls")
        return merged_segments, merged_plane_models
    
    # ========================================================================
    # STAGE 5: CONVERT TO WALLSEGMENT OBJECTS
    # ========================================================================
    
    def convert_to_wall_segments(self, segments: List[o3d.geometry.PointCloud],
                                 plane_models: List[np.ndarray]) -> List[WallSegment]:
        """
        Convert detected segments to WallSegment objects.
        """
        logger.info("Converting to WallSegment objects...")
        walls = []
        
        for wall_id, (seg, plane_model) in enumerate(zip(segments, plane_models)):
            points = np.asarray(seg.points)
            
            if len(points) < self.config.min_cluster_points:
                continue
            
            # Extract plane normal
            normal_3d = np.array(plane_model[:3])
            normal_3d = normal_3d / np.linalg.norm(normal_3d)
            normal_2d = normal_3d[:2]  # XY projection
            normal_2d = normal_2d / np.linalg.norm(normal_2d) if np.linalg.norm(normal_2d) > 0 else np.array([1.0, 0.0])
            
            # Determine orientation (Manhattan)
            if abs(normal_2d[0]) > abs(normal_2d[1]):
                orientation = "Y-aligned"  # Normal points in X direction
            else:
                orientation = "X-aligned"  # Normal points in Y direction
            
            # Calculate bounding box in 2D
            points_2d = points[:, :2]
            
            if orientation == "X-aligned":
                # Wall extends along X
                x_min, x_max = points_2d[:, 0].min(), points_2d[:, 0].max()
                y_pos = np.median(points_2d[:, 1])
                boundary_line_2d = np.array([[x_min, y_pos], [x_max, y_pos]])
                length = x_max - x_min
                thickness_vals = points_2d[:, 1]
            else:  # Y-aligned
                # Wall extends along Y
                y_min, y_max = points_2d[:, 1].min(), points_2d[:, 1].max()
                x_pos = np.median(points_2d[:, 0])
                boundary_line_2d = np.array([[x_pos, y_min], [x_pos, y_max]])
                length = y_max - y_min
                thickness_vals = points_2d[:, 0]
            
            # Calculate thickness (spread perpendicular to wall)
            thickness = np.percentile(np.abs(thickness_vals - np.median(thickness_vals)) * 2, 
                                     self.config.thickness_percentile)
            thickness = np.clip(thickness, self.config.min_wall_thickness, self.config.max_wall_thickness)
            
            if thickness < self.config.min_wall_thickness or thickness > self.config.max_wall_thickness:
                thickness = self.config.default_wall_thickness
            
            # Z properties
            z_min = points[:, 2].min()
            z_max = points[:, 2].max()
            height = z_max - z_min
            
            # Validation
            if length < self.config.min_wall_length or height < self.config.min_wall_height:
                logger.debug(f"  Skipping wall {wall_id}: L={length:.2f}m, H={height:.2f}m")
                continue
            
            # Create WallSegment
            wall = WallSegment(
                wall_id=wall_id,
                points=points,
                point_indices=np.arange(len(points)),  # Relative to segment
                normal_2d=normal_2d,
                orientation=orientation,
                thickness=thickness,
                height=height,
                z_min=z_min,
                z_max=z_max,
                boundary_line_2d=boundary_line_2d,
                length=length,
                num_points=len(points),
                refinement_applied=["advanced_ransac"],
                is_merged=False,
                merged_from_ids=[]
            )
            
            walls.append(wall)
            logger.debug(f"  Wall {wall_id}: {orientation}, L={length:.2f}m, H={height:.2f}m, "
                       f"T={thickness:.2f}m, {len(points):,} pts")
        
        logger.info(f"Created {len(walls)} WallSegment objects")
        return walls
    
    # ========================================================================
    # MAIN DETECTION PIPELINE
    # ========================================================================
    
    def detect_walls(self, pcd: o3d.geometry.PointCloud) -> List[WallSegment]:
        """
        Execute complete advanced RANSAC wall detection pipeline.
        
        Pipeline:
        1. Iterative RANSAC plane detection
        2. DBSCAN clustering per plane
        3. In-plane merging
        4. Cross-plane merging
        5. Convert to WallSegment objects
        
        Args:
            pcd: Preprocessed point cloud (vertical walls only)
            
        Returns:
            List of WallSegment objects
        """
        logger.info("="*70)
        logger.info("ADVANCED RANSAC WALL DETECTION")
        logger.info("="*70)
        
        # Stage 1: RANSAC plane detection
        planes = self.iterative_ransac_vertical_planes(pcd)
        
        if not planes:
            logger.warning("No vertical planes detected")
            return []
        
        # Stage 2: DBSCAN clustering per plane
        all_segments = []
        all_plane_models = []
        
        for i, (plane_model, plane_pcd) in enumerate(planes, start=1):
            logger.info(f"\nProcessing plane {i} ({len(plane_pcd.points):,} points)...")
            clusters = self.dbscan_clusters_in_plane(plane_pcd, plane_model, i)
            
            # Stage 3: In-plane merging
            merged_clusters = self.merge_clusters_in_plane(clusters, plane_model)
            
            all_segments.extend(merged_clusters)
            all_plane_models.extend([plane_model] * len(merged_clusters))
        
        logger.info(f"\nTotal segments before cross-plane merging: {len(all_segments)}")
        
        # Stage 4: Cross-plane merging
        final_segments, final_plane_models = self.final_merge_across_planes(
            all_segments, all_plane_models
        )
        
        # Stage 5: Convert to WallSegment objects
        walls = self.convert_to_wall_segments(final_segments, final_plane_models)
        
        logger.info("="*70)
        logger.info(f"DETECTION COMPLETE: {len(walls)} walls")
        logger.info("="*70)
        
        return walls


# ============================================================================
# STANDALONE TESTING
# ============================================================================

if __name__ == "__main__":
    import sys
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    if len(sys.argv) < 2:
        print("Usage: python advanced_ransac_detector.py <point_cloud.ply>")
        sys.exit(1)
    
    pcd_path = sys.argv[1]
    pcd = o3d.io.read_point_cloud(pcd_path)
    
    print(f"Loaded: {len(pcd.points):,} points")
    
    config = WallSegmentationConfig()
    detector = AdvancedRANSACDetector(config)
    walls = detector.detect_walls(pcd)
    
    print(f"\nDetected {len(walls)} wall segments:")
    for wall in walls:
        print(f"  Wall {wall.wall_id}: {wall.orientation}, L={wall.length:.2f}m, "
              f"H={wall.height:.2f}m, {wall.num_points:,} pts")
