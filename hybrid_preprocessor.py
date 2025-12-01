#!/usr/bin/env python3
"""
HybridBIM Preprocessing Module
================================
Combines Live BIM 3-phase vertical filtering with memory optimization.

Processing Pipeline:
1. Memory safety check (downsample to 50k if exceeded)
2. Normal estimation
3. Horizontal plane removal (iterative RANSAC, 8 loops)
4. Band-cutting (7cm exclusion zone)
5. Vertical filtering (6° tolerance)

NOTE: Initial 5cm downsampling is handled in main pipeline.

Based on:
- keep_vertical_auto_strict.py (Live BIM)
- incremental_reconstruction_adaptive_fixed.py (Incremental)

Author: HybridBIM System
Date: 2025-11-25
"""

import numpy as np
import open3d as o3d
from typing import Tuple, List, Optional
import time
import logging

from hybrid_config import PreprocessingConfig, ProcessedData


# ============================================================================
# LOGGING SETUP
# ============================================================================

logger = logging.getLogger(__name__)


# ============================================================================
# HYBRID PREPROCESSOR CLASS
# ============================================================================

class HybridPreprocessor:
    """
    Hybrid preprocessing pipeline for wall-focused point cloud filtering.
    
    Combines:
    - Memory optimization (Incremental)
    - 3-phase vertical filtering (Live BIM)
    """
    
    def __init__(self, config: PreprocessingConfig):
        """
        Initialize preprocessor with configuration.
        
        Args:
            config: PreprocessingConfig instance with all parameters
        """
        self.config = config
        logger.info("HybridPreprocessor initialized")
        logger.debug(f"Config: memory_limit={config.max_points_memory_limit}, "
                    f"vertical_tol={config.vertical_angle_tolerance_deg}°")
    
    # ========================================================================
    # STAGE 1: MEMORY SAFETY CHECK
    # ========================================================================
    
    def check_memory_and_downsample(self, pcd: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
        """
        Memory safety check - force downsample if exceeding limit.
        
        Based on: incremental_reconstruction_adaptive_fixed.py
        Memory optimization for 16GB+ systems with configurable point limit.
        
        Args:
            pcd: Input point cloud
            
        Returns:
            Memory-safe point cloud
        """
        point_count = len(pcd.points)
        
        if point_count <= self.config.max_points_memory_limit:
            logger.debug(f"Memory check OK: {point_count:,} ≤ {self.config.max_points_memory_limit:,}")
            return pcd
        
        # Force downsample to stay within memory limit
        logger.warning(f"Memory limit exceeded: {point_count:,} > {self.config.max_points_memory_limit:,}")
        
        # Calculate required voxel size to reach target
        points = np.asarray(pcd.points)
        bbox_size = points.max(axis=0) - points.min(axis=0)
        volume = np.prod(bbox_size)
        
        # Estimate voxel size needed
        # target_voxel_count = max_points
        # voxel_volume = volume / target_voxel_count
        # voxel_size = voxel_volume^(1/3)
        target_voxel_count = self.config.max_points_memory_limit
        voxel_volume = volume / target_voxel_count
        voxel_size = max(voxel_volume ** (1/3), 0.03)  # Minimum 3cm
        
        downsampled = pcd.voxel_down_sample(voxel_size)
        points_after = len(downsampled.points)
        
        logger.info(f"Memory downsample: {point_count:,} → {points_after:,} points "
                   f"(voxel_size={voxel_size:.3f}m)")
        
        return downsampled
    
    # ========================================================================
    # STAGE 2: NORMAL ESTIMATION
    # ========================================================================
    
    def estimate_normals(self, pcd: o3d.geometry.PointCloud, k: Optional[int] = None) -> None:
        """
        Estimate point cloud normals using KNN.
        
        Based on: keep_vertical_auto_strict.py
        
        Args:
            pcd: Point cloud (modified in-place)
            k: Number of nearest neighbors (default from config)
        """
        if k is None:
            k = self.config.normal_estimation_knn
        
        logger.debug(f"Estimating normals (KNN={k})...")
        
        # Estimate normals
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamKNN(knn=k)
        )
        
        # Orient normals consistently
        pcd.orient_normals_consistent_tangent_plane(k)
        
        logger.debug(f"Normals estimated for {len(pcd.points):,} points")
    
    # ========================================================================
    # STAGE 3: HORIZONTAL PLANE REMOVAL (from Live BIM)
    # ========================================================================
    
    def remove_horizontal_planes_iter(
        self,
        pcd: o3d.geometry.PointCloud,
        up: Optional[np.ndarray] = None
    ) -> Tuple[o3d.geometry.PointCloud, List[np.ndarray]]:
        """
        Iteratively remove horizontal planes (floors/ceilings) using RANSAC.
        
        Based on: keep_vertical_auto_strict.py
        Live BIM approach: 8 loops, 3000 iterations, 8° tolerance
        
        Args:
            pcd: Input point cloud
            up: Gravity direction vector (default [0,0,1])
            
        Returns:
            Tuple of (filtered_pcd, detected_planes)
            - filtered_pcd: Point cloud with horizontal planes removed
            - detected_planes: List of plane models [a,b,c,d]
        """
        if up is None:
            up = self.config.gravity_direction
        
        # Normalize gravity direction
        up = up / np.linalg.norm(up)
        
        remaining_pcd = o3d.geometry.PointCloud(pcd)
        detected_planes = []
        
        cos_tolerance = self.config.get_horizontal_cos_tolerance()
        
        logger.info(f"Removing horizontal planes (max_loops={self.config.horizontal_ransac_loops}, "
                   f"angle_tol={self.config.horizontal_angle_tolerance_deg}°)...")
        
        for loop_idx in range(self.config.horizontal_ransac_loops):
            if len(remaining_pcd.points) < 1000:
                logger.debug(f"  Loop {loop_idx+1}: Insufficient points ({len(remaining_pcd.points)}), stopping")
                break
            
            # RANSAC plane segmentation
            plane_model, inliers = remaining_pcd.segment_plane(
                distance_threshold=self.config.horizontal_ransac_distance,
                ransac_n=3,
                num_iterations=self.config.horizontal_ransac_iterations
            )
            
            # Extract and normalize plane normal
            normal = np.array(plane_model[:3], dtype=float)
            normal = normal / np.linalg.norm(normal)
            
            # Check if plane is horizontal (normal parallel to gravity)
            is_horizontal = abs(normal @ up) >= cos_tolerance
            has_enough_inliers = len(inliers) >= self.config.horizontal_min_inliers
            
            if is_horizontal and has_enough_inliers:
                detected_planes.append(plane_model)
                remaining_pcd = remaining_pcd.select_by_index(inliers, invert=True)
                
                logger.debug(f"  Loop {loop_idx+1}: Removed horizontal plane "
                           f"({len(inliers):,} points, normal={normal})")
            else:
                # No more horizontal planes found
                reason = "not horizontal" if not is_horizontal else "insufficient inliers"
                logger.debug(f"  Loop {loop_idx+1}: Stopping ({reason})")
                break
        
        points_removed = len(pcd.points) - len(remaining_pcd.points)
        logger.info(f"Horizontal plane removal: {len(pcd.points):,} → {len(remaining_pcd.points):,} points "
                   f"({points_removed:,} removed, {len(detected_planes)} planes)")
        
        return remaining_pcd, detected_planes
    
    # ========================================================================
    # STAGE 4: BAND-CUTTING (from Live BIM)
    # ========================================================================
    
    def band_cut_near_planes(
        self,
        pcd: o3d.geometry.PointCloud,
        planes: List[np.ndarray]
    ) -> Tuple[o3d.geometry.PointCloud, int]:
        """
        Remove points within band distance of detected horizontal planes.
        
        Based on: keep_vertical_auto_strict.py
        Live BIM approach: 7cm exclusion zone
        
        Args:
            pcd: Input point cloud
            planes: List of plane models [a,b,c,d]
            
        Returns:
            Tuple of (filtered_pcd, num_removed)
        """
        if not planes:
            logger.debug("Band-cutting: No planes provided, skipping")
            return pcd, 0
        
        band_distance = self.config.band_cut_distance
        logger.debug(f"Band-cutting within {band_distance}m of {len(planes)} planes...")
        
        points = np.asarray(pcd.points)
        keep_mask = np.ones(len(points), dtype=bool)
        
        for plane_idx, plane_model in enumerate(planes):
            a, b, c, d = plane_model
            normal = np.array([a, b, c], dtype=float)
            denom = np.linalg.norm(normal) + 1e-12
            
            # Calculate distance from each point to plane
            distances = np.abs(points @ normal + d) / denom
            
            # Mark points within band for removal
            keep_mask &= (distances >= band_distance)
        
        # Select points outside all bands
        keep_indices = np.where(keep_mask)[0]
        filtered_pcd = pcd.select_by_index(keep_indices)
        
        num_removed = len(points) - len(keep_indices)
        logger.info(f"Band-cutting: {len(points):,} → {len(keep_indices):,} points "
                   f"({num_removed:,} removed)")
        
        return filtered_pcd, num_removed
    
    # ========================================================================
    # STAGE 5: VERTICAL FILTERING (from Live BIM)
    # ========================================================================
    
    def keep_vertical_only(
        self,
        pcd: o3d.geometry.PointCloud,
        up: Optional[np.ndarray] = None
    ) -> o3d.geometry.PointCloud:
        """
        Keep only points with vertical normals (perpendicular to gravity).
        
        Based on: keep_vertical_auto_strict.py
        Live BIM approach: 6° tolerance
        
        Args:
            pcd: Input point cloud
            up: Gravity direction vector (default [0,0,1])
            
        Returns:
            Filtered point cloud with only vertical surfaces
        """
        if up is None:
            up = self.config.gravity_direction
        
        # Ensure normals are computed
        if not pcd.has_normals():
            logger.warning("No normals found, estimating...")
            self.estimate_normals(pcd)
        
        # Normalize gravity direction
        up = up / np.linalg.norm(up)
        
        normals = np.asarray(pcd.normals)
        
        # Vertical surfaces have normals perpendicular to gravity
        # |normal · up| should be close to 0 for vertical surfaces
        # Tolerance: sin(angle) for small angles
        sin_tolerance = self.config.get_vertical_sin_tolerance()
        
        # Calculate dot product with gravity
        dot_products = np.abs(normals @ up)
        
        # Keep points where normal is nearly perpendicular to gravity
        vertical_mask = dot_products <= sin_tolerance
        
        vertical_indices = np.where(vertical_mask)[0]
        filtered_pcd = pcd.select_by_index(vertical_indices)
        
        num_removed = len(pcd.points) - len(vertical_indices)
        logger.info(f"Vertical filtering: {len(pcd.points):,} → {len(vertical_indices):,} points "
                   f"({num_removed:,} non-vertical removed, "
                   f"tolerance={self.config.vertical_angle_tolerance_deg}°)")
        
        return filtered_pcd
    
    # ========================================================================
    # MAIN PREPROCESSING PIPELINE
    # ========================================================================
    
    def preprocess(self, pcd: o3d.geometry.PointCloud) -> ProcessedData:
        """
        Execute complete hybrid preprocessing pipeline.
        
        Pipeline:
        1. Memory safety check (configurable limit)
        2. Normal estimation (KNN=30)
        3. Horizontal plane removal (8 loops RANSAC)
        4. Band-cutting (7cm exclusion)
        5. Vertical filtering (6° tolerance)
        
        NOTE: Initial 5cm downsampling is done in main pipeline before this.
        
        Args:
            pcd: Input point cloud (already downsampled to 5cm)
            
        Returns:
            ProcessedData with filtered wall points and statistics
        """
        start_time = time.time()
        
        logger.info("=" * 60)
        logger.info("PREPROCESSING PIPELINE START")
        logger.info("=" * 60)
        
        original_point_count = len(pcd.points)
        statistics = {
            'original_points': original_point_count,
            'stages': {}
        }
        
        # Stage 1: Memory safety check
        logger.info("[Stage 1/5] Memory safety check...")
        pcd_safe = self.check_memory_and_downsample(pcd)
        statistics['stages']['memory_check'] = {
            'points_before': original_point_count,
            'points_after': len(pcd_safe.points),
            'limit_exceeded': original_point_count > self.config.max_points_memory_limit
        }
        
        # Stage 2: Normal estimation
        logger.info("[Stage 2/5] Normal estimation...")
        if pcd_safe.has_normals():
            logger.debug("Normals already present, skipping estimation")
            statistics['stages']['normal_estimation'] = {
                'knn': self.config.normal_estimation_knn,
                'skipped': True
            }
        else:
            self.estimate_normals(pcd_safe)
            statistics['stages']['normal_estimation'] = {
                'knn': self.config.normal_estimation_knn,
                'skipped': False
            }
        
        # Stage 3: Horizontal plane removal
        logger.info("[Stage 3/5] Horizontal plane removal...")
        pcd_no_horizontal, detected_planes = self.remove_horizontal_planes_iter(pcd_safe)
        statistics['stages']['horizontal_removal'] = {
            'points_before': len(pcd_safe.points),
            'points_after': len(pcd_no_horizontal.points),
            'points_removed': len(pcd_safe.points) - len(pcd_no_horizontal.points),
            'planes_detected': len(detected_planes)
        }
        
        # Stage 4: Band-cutting
        logger.info("[Stage 4/5] Band-cutting around horizontal planes...")
        pcd_band_cut, num_band_removed = self.band_cut_near_planes(pcd_no_horizontal, detected_planes)
        statistics['stages']['band_cutting'] = {
            'points_before': len(pcd_no_horizontal.points),
            'points_after': len(pcd_band_cut.points),
            'points_removed': num_band_removed,
            'band_distance': self.config.band_cut_distance
        }
        
        # Stage 5: Vertical filtering
        logger.info("[Stage 5/5] Vertical surface filtering...")
        pcd_vertical = self.keep_vertical_only(pcd_band_cut)
        statistics['stages']['vertical_filtering'] = {
            'points_before': len(pcd_band_cut.points),
            'points_after': len(pcd_vertical.points),
            'points_removed': len(pcd_band_cut.points) - len(pcd_vertical.points),
            'angle_tolerance_deg': self.config.vertical_angle_tolerance_deg
        }
        
        # Final statistics
        final_point_count = len(pcd_vertical.points)
        total_time = time.time() - start_time
        
        statistics['final_points'] = final_point_count
        statistics['total_points_removed'] = original_point_count - final_point_count
        statistics['removal_percentage'] = (1 - final_point_count / original_point_count) * 100 \
            if original_point_count > 0 else 0
        statistics['processing_time_sec'] = total_time
        
        logger.info("=" * 60)
        logger.info("PREPROCESSING PIPELINE COMPLETE")
        logger.info(f"Total: {original_point_count:,} → {final_point_count:,} wall points "
                   f"({statistics['total_points_removed']:,} removed, "
                   f"{statistics['removal_percentage']:.1f}%)")
        logger.info(f"Processing time: {total_time:.2f}s")
        logger.info("=" * 60)
        
        # Create ProcessedData output
        wall_points = np.asarray(pcd_vertical.points)
        wall_indices = np.arange(len(wall_points))  # New indices after filtering
        
        processed_data = ProcessedData(
            wall_points=wall_points,
            wall_indices=wall_indices,
            removed_horizontal_planes=detected_planes,
            statistics=statistics
        )
        
        return processed_data


# ============================================================================
# STANDALONE TESTING
# ============================================================================

if __name__ == "__main__":
    import sys
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    if len(sys.argv) < 2:
        print("Usage: python hybrid_preprocessor.py <input.ply> [output.ply]")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "preprocessed_walls.ply"
    
    print(f"\n{'='*60}")
    print("HybridBIM Preprocessor - Standalone Test")
    print(f"{'='*60}\n")
    
    # Load point cloud
    print(f"Loading: {input_file}")
    pcd = o3d.io.read_point_cloud(input_file)
    if pcd.is_empty():
        print("Error: Empty point cloud")
        sys.exit(1)
    
    print(f"Loaded: {len(pcd.points):,} points\n")
    
    # Create preprocessor with default config
    config = PreprocessingConfig()
    preprocessor = HybridPreprocessor(config)
    
    # Run preprocessing
    processed_data = preprocessor.preprocess(pcd)
    
    # Save output
    print(f"\nSaving wall points to: {output_file}")
    wall_pcd = o3d.geometry.PointCloud()
    wall_pcd.points = o3d.utility.Vector3dVector(processed_data.wall_points)
    o3d.io.write_point_cloud(output_file, wall_pcd)
    
    print("\n" + "="*60)
    print("PREPROCESSING TEST COMPLETE")
    print(f"Wall points saved: {len(processed_data.wall_points):,}")
    print(f"Planes detected: {len(processed_data.removed_horizontal_planes)}")
    print("="*60 + "\n")
