#!/usr/bin/env python3
"""
HybridBIM Wall Refinement Module
==================================
5-stage wall refinement pipeline for improving segmentation accuracy.

Refinement Pipeline:
1. Co-planar merging (merge parallel walls at similar positions)
2. Height consensus (MAD-based outlier filtering + building-wide standardization)
3. Floor anchoring (percentile-based floor detection + Z-alignment)
4. Spatial impossibility filtering (remove unrealistic dimensions)
5. Adjacent wall merging (merge overlapping segments)

Based on:
- incremental_reconstruction_adaptive_fixed.py (5-stage refinement)
- keep_vertical_auto_strict.py (height handling - Live BIM)

Author: HybridBIM System
Date: 2025-11-25
"""

import numpy as np
from typing import List, Tuple, Optional
import logging
from copy import deepcopy

from hybrid_config import WallRefinementConfig, WallSegment


# ============================================================================
# LOGGING SETUP
# ============================================================================

logger = logging.getLogger(__name__)


# ============================================================================
# HYBRID WALL REFINER CLASS
# ============================================================================

class HybridWallRefiner:
    """
    5-stage wall refinement pipeline.
    
    Combines:
    - Incremental adaptive refinement strategies
    - Live BIM height handling approach
    """
    
    def __init__(self, config: WallRefinementConfig):
        """
        Initialize refiner with configuration.
        
        Args:
            config: WallRefinementConfig instance
        """
        self.config = config
        logger.info("HybridWallRefiner initialized")
        logger.debug(f"Config: height_consensus={config.enable_height_consensus}, "
                    f"floor_anchoring={config.enable_floor_anchoring}, "
                    f"spatial_filtering={config.enable_spatial_filtering}")
    
    # ========================================================================
    # MAIN REFINEMENT PIPELINE
    # ========================================================================
    
    def refine_walls(self, walls: List[WallSegment]) -> List[WallSegment]:
        """
        Execute complete 5-stage refinement pipeline.
        
        Pipeline:
        1. Co-planar merging
        2. Height consensus (MAD-based)
        3. Floor anchoring
        4. Spatial impossibility filtering
        5. Adjacent wall merging
        
        Args:
            walls: List of WallSegment objects from segmentation
            
        Returns:
            Refined list of WallSegment objects
        """
        if len(walls) == 0:
            logger.warning("No walls to refine")
            return []
        
        logger.info("=" * 60)
        logger.info("WALL REFINEMENT PIPELINE START")
        logger.info("=" * 60)
        logger.info(f"Input: {len(walls)} walls")
        
        refined = walls
        
        # Stage 1: Co-planar merging
        logger.info("\n[Stage 1/5] Co-planar merging...")
        refined = self._merge_coplanar_walls(refined)
        logger.info(f"  After co-planar merging: {len(refined)} walls")
        
        # Stage 2: Height consensus
        if self.config.enable_height_consensus:
            logger.info("\n[Stage 2/5] Height consensus (MAD-based)...")
            refined = self._apply_height_consensus(refined)
        else:
            logger.info("\n[Stage 2/5] Height consensus DISABLED")
        
        # Stage 3: Floor anchoring
        if self.config.enable_floor_anchoring:
            logger.info("\n[Stage 3/5] Floor anchoring...")
            refined = self._anchor_to_floor(refined)
        else:
            logger.info("\n[Stage 3/5] Floor anchoring DISABLED")
        
        # Stage 4: Spatial impossibility filtering
        if self.config.enable_spatial_filtering:
            logger.info("\n[Stage 4/5] Spatial impossibility filtering...")
            refined = self._filter_spatial_impossibilities(refined)
            logger.info(f"  After spatial filtering: {len(refined)} walls")
        else:
            logger.info("\n[Stage 4/5] Spatial filtering DISABLED")
        
        # Stage 5: Adjacent wall merging
        if self.config.enable_adjacent_merging:
            logger.info("\n[Stage 5/6] Adjacent wall merging...")
            refined = self._merge_adjacent_walls(refined)
            logger.info(f"  After adjacent merging: {len(refined)} walls")
        else:
            logger.info("\n[Stage 5/6] Adjacent merging DISABLED")
        
        # Stage 6: Wall connectivity analysis (from research paper)
        logger.info("\n[Stage 6/6] Wall connectivity analysis...")
        refined = self._analyze_wall_connectivity(refined)
        logger.info(f"  After connectivity analysis: {len(refined)} walls")
        
        logger.info("=" * 60)
        logger.info("WALL REFINEMENT PIPELINE COMPLETE")
        logger.info(f"Final: {len(refined)} walls (from {len(walls)} initial)")
        logger.info("=" * 60)
        
        return refined
    
    # ========================================================================
    # STAGE 1: CO-PLANAR MERGING
    # ========================================================================
    
    def _merge_coplanar_walls(self, walls: List[WallSegment]) -> List[WallSegment]:
        """
        Merge walls that are co-planar (same orientation, similar position).
        
        Based on: incremental_reconstruction_adaptive_fixed.py proximity clustering
        
        Args:
            walls: List of walls
            
        Returns:
            Merged list of walls
        """
        if len(walls) < 2:
            return walls
        
        # Separate by orientation
        x_aligned = [w for w in walls if w.orientation == "X-aligned"]
        y_aligned = [w for w in walls if w.orientation == "Y-aligned"]
        
        merged_walls = []
        
        # Merge X-aligned walls
        if len(x_aligned) > 0:
            merged_x = self._merge_walls_by_orientation(x_aligned, "X-aligned")
            merged_walls.extend(merged_x)
            logger.debug(f"  X-aligned: {len(x_aligned)} → {len(merged_x)} walls")
        
        # Merge Y-aligned walls
        if len(y_aligned) > 0:
            merged_y = self._merge_walls_by_orientation(y_aligned, "Y-aligned")
            merged_walls.extend(merged_y)
            logger.debug(f"  Y-aligned: {len(y_aligned)} → {len(merged_y)} walls")
        
        return merged_walls
    
    def _merge_walls_by_orientation(
        self,
        walls: List[WallSegment],
        orientation: str
    ) -> List[WallSegment]:
        """
        Merge walls with same orientation based on position similarity.
        
        Args:
            walls: Walls with same orientation
            orientation: "X-aligned" or "Y-aligned"
            
        Returns:
            Merged walls
        """
        if len(walls) < 2:
            return walls
        
        # Get perpendicular positions
        positions = []
        for wall in walls:
            if orientation == "X-aligned":
                pos = wall.boundary_line_2d.mean(axis=0)[1]  # Y coordinate
            else:
                pos = wall.boundary_line_2d.mean(axis=0)[0]  # X coordinate
            positions.append(pos)
        
        positions = np.array(positions)
        
        # Sort walls by position
        sorted_indices = np.argsort(positions)
        sorted_walls = [walls[i] for i in sorted_indices]
        sorted_positions = positions[sorted_indices]
        
        # Merge adjacent walls with similar positions
        merged = []
        i = 0
        
        while i < len(sorted_walls):
            current_wall = sorted_walls[i]
            current_pos = sorted_positions[i]
            
            # Find all walls within tolerance
            merge_group = [current_wall]
            j = i + 1
            
            while j < len(sorted_walls):
                next_pos = sorted_positions[j]
                
                if abs(next_pos - current_pos) <= self.config.coplanar_position_tolerance:
                    # Check if they're connected (gap check)
                    if self._walls_are_connected(current_wall, sorted_walls[j]):
                        merge_group.append(sorted_walls[j])
                    j += 1
                else:
                    break
            
            # Merge group if multiple walls
            if len(merge_group) > 1:
                merged_wall = self._merge_wall_group(merge_group, orientation)
                merged.append(merged_wall)
                logger.debug(f"    Merged {len(merge_group)} walls at position {current_pos:.2f}m")
            else:
                merged.append(current_wall)
            
            i = j
        
        return merged
    
    def _walls_are_connected(self, wall1: WallSegment, wall2: WallSegment) -> bool:
        """
        Check if two walls are connected (gap less than tolerance).
        
        Args:
            wall1, wall2: Walls to check
            
        Returns:
            True if connected
        """
        # Get parallel coordinates (along wall direction)
        if wall1.orientation == "X-aligned":
            # Use X coordinates
            min1, max1 = wall1.boundary_line_2d[:, 0].min(), wall1.boundary_line_2d[:, 0].max()
            min2, max2 = wall2.boundary_line_2d[:, 0].min(), wall2.boundary_line_2d[:, 0].max()
        else:
            # Use Y coordinates
            min1, max1 = wall1.boundary_line_2d[:, 1].min(), wall1.boundary_line_2d[:, 1].max()
            min2, max2 = wall2.boundary_line_2d[:, 1].min(), wall2.boundary_line_2d[:, 1].max()
        
        # Check gap between walls
        gap = min(abs(max1 - min2), abs(max2 - min1))
        
        return gap <= self.config.coplanar_gap_tolerance
    
    def _merge_wall_group(
        self,
        walls: List[WallSegment],
        orientation: str
    ) -> WallSegment:
        """
        Merge multiple walls into one.
        
        Args:
            walls: List of walls to merge
            orientation: "X-aligned" or "Y-aligned"
            
        Returns:
            Merged wall
        """
        # Combine points
        all_points = np.vstack([w.points for w in walls])
        all_indices = np.concatenate([w.point_indices for w in walls])
        
        # Calculate new boundary (min/max of all boundaries)
        all_boundaries = np.vstack([w.boundary_line_2d for w in walls])
        
        if orientation == "X-aligned":
            x_min = all_boundaries[:, 0].min()
            x_max = all_boundaries[:, 0].max()
            y_mean = all_boundaries[:, 1].mean()
            new_boundary = np.array([[x_min, y_mean], [x_max, y_mean]])
        else:
            x_mean = all_boundaries[:, 0].mean()
            y_min = all_boundaries[:, 1].min()
            y_max = all_boundaries[:, 1].max()
            new_boundary = np.array([[x_mean, y_min], [x_mean, y_max]])
        
        # Calculate merged properties
        merged_thickness = np.mean([w.thickness for w in walls])
        merged_height = np.mean([w.height for w in walls])
        merged_z_min = min(w.z_min for w in walls)
        merged_z_max = max(w.z_max for w in walls)
        merged_length = np.linalg.norm(new_boundary[1] - new_boundary[0])
        
        # Create merged wall
        merged_wall = WallSegment(
            wall_id=walls[0].wall_id,
            points=all_points,
            point_indices=all_indices,
            normal_2d=walls[0].normal_2d,
            orientation=orientation,
            thickness=merged_thickness,
            height=merged_height,
            z_min=merged_z_min,
            z_max=merged_z_max,
            boundary_line_2d=new_boundary,
            length=merged_length,
            num_points=len(all_points),
            refinement_applied=["coplanar_merged"],
            is_merged=True,
            merged_from_ids=[w.wall_id for w in walls]
        )
        
        return merged_wall
    
    # ========================================================================
    # STAGE 2: HEIGHT CONSENSUS (Live BIM + Incremental MAD)
    # ========================================================================
    
    def _apply_height_consensus(self, walls: List[WallSegment]) -> List[WallSegment]:
        """
        Apply height consensus using MAD-based outlier filtering.
        
        Based on:
        - Live BIM: Use detected heights from all walls
        - Incremental: MAD-based consensus filtering
        
        Args:
            walls: List of walls
            
        Returns:
            Walls with consensus height applied to outliers
        """
        if len(walls) < self.config.consensus_min_walls:
            logger.debug(f"  Insufficient walls ({len(walls)}) for consensus, skipping")
            return walls
        
        # Collect all heights
        heights = np.array([w.height for w in walls])
        
        # Calculate median and MAD
        median_height = np.median(heights)
        mad = np.median(np.abs(heights - median_height))
        
        # MAD-based outlier detection
        # Modified Z-score = 0.6745 * (height - median) / MAD
        # Outliers: |modified Z-score| > threshold
        if mad > 0:
            modified_z_scores = 0.6745 * (heights - median_height) / mad
            outlier_mask = np.abs(modified_z_scores) > self.config.mad_outlier_threshold
        else:
            outlier_mask = np.zeros(len(heights), dtype=bool)
        
        # Calculate consensus height from non-outliers
        if outlier_mask.sum() < len(heights):
            consensus_height = np.median(heights[~outlier_mask])
        else:
            consensus_height = median_height
        
        num_outliers = outlier_mask.sum()
        
        logger.info(f"  Height consensus: median={median_height:.2f}m, "
                   f"MAD={mad:.2f}m, consensus={consensus_height:.2f}m")
        logger.info(f"  Outliers detected: {num_outliers}/{len(walls)}")
        
        # Apply consensus to outliers and unrealistic heights
        refined_walls = []
        for i, wall in enumerate(walls):
            updated_wall = deepcopy(wall)
            
            # Apply consensus if:
            # 1. Outlier by MAD
            # 2. Height outside realistic range
            is_outlier = outlier_mask[i]
            is_unrealistic = (
                wall.height < self.config.min_realistic_height or
                wall.height > self.config.max_realistic_height
            )
            
            if is_outlier or is_unrealistic:
                # Update height and z_max
                updated_wall.height = consensus_height
                updated_wall.z_max = updated_wall.z_min + consensus_height
                
                if "height_consensus" not in updated_wall.refinement_applied:
                    updated_wall.refinement_applied.append("height_consensus")
                
                reason = "outlier" if is_outlier else "unrealistic"
                logger.debug(f"    Wall {wall.wall_id}: Height {wall.height:.2f}m → "
                           f"{consensus_height:.2f}m ({reason})")
            
            refined_walls.append(updated_wall)
        
        return refined_walls
    
    # ========================================================================
    # STAGE 3: FLOOR ANCHORING
    # ========================================================================
    
    def _anchor_to_floor(self, walls: List[WallSegment]) -> List[WallSegment]:
        """
        Anchor all walls to detected floor level.
        
        Based on: incremental_reconstruction_adaptive_fixed.py
        Floor detection using percentile-based robust estimation.
        
        Args:
            walls: List of walls
            
        Returns:
            Floor-anchored walls
        """
        if len(walls) == 0:
            return walls
        
        # Detect floor level from all wall z_min values
        z_mins = np.array([w.z_min for w in walls])
        
        # Use percentile for robust floor detection
        floor_z = np.percentile(z_mins, self.config.floor_percentile)
        
        logger.info(f"  Detected floor level: {floor_z:.3f}m "
                   f"({self.config.floor_percentile}th percentile of z_min)")
        
        # Anchor all walls to floor
        refined_walls = []
        for wall in walls:
            updated_wall = deepcopy(wall)
            
            # Only update if wall is close to floor
            if abs(wall.z_min - floor_z) <= self.config.floor_tolerance:
                original_z_min = wall.z_min
                updated_wall.z_min = floor_z
                updated_wall.z_max = floor_z + wall.height
                
                if "floor_anchored" not in updated_wall.refinement_applied:
                    updated_wall.refinement_applied.append("floor_anchored")
                
                if abs(original_z_min - floor_z) > 0.01:
                    logger.debug(f"    Wall {wall.wall_id}: z_min {original_z_min:.3f}m → {floor_z:.3f}m")
            
            refined_walls.append(updated_wall)
        
        return refined_walls
    
    # ========================================================================
    # STAGE 4: SPATIAL IMPOSSIBILITY FILTERING
    # ========================================================================
    
    def _filter_spatial_impossibilities(self, walls: List[WallSegment]) -> List[WallSegment]:
        """
        Remove walls with spatially impossible dimensions.
        
        Based on: incremental_reconstruction_adaptive_fixed.py
        
        Filters:
        - Unrealistic heights (<2.0m or >6.0m)
        - Unrealistic thicknesses (>0.5m)
        - Too short walls (<1.0m)
        
        Args:
            walls: List of walls
            
        Returns:
            Filtered walls
        """
        filtered = []
        removed_count = 0
        
        for wall in walls:
            keep = True
            removal_reason = []
            
            # Check height
            if self.config.filter_unrealistic_heights:
                if wall.height < self.config.min_realistic_height:
                    keep = False
                    removal_reason.append(f"height too low ({wall.height:.2f}m)")
                elif wall.height > self.config.max_realistic_height:
                    keep = False
                    removal_reason.append(f"height too high ({wall.height:.2f}m)")
            
            # Check thickness
            if self.config.filter_unrealistic_thicknesses:
                if wall.thickness > 0.5:  # Max 50cm
                    keep = False
                    removal_reason.append(f"thickness excessive ({wall.thickness:.2f}m)")
            
            # Check length
            if self.config.filter_short_walls:
                if wall.length < 1.0:  # Min 1m
                    keep = False
                    removal_reason.append(f"length too short ({wall.length:.2f}m)")
            
            if keep:
                filtered.append(wall)
            else:
                removed_count += 1
                logger.debug(f"    Removed wall {wall.wall_id}: {', '.join(removal_reason)}")
        
        if removed_count > 0:
            logger.info(f"  Spatial filtering removed {removed_count} impossible walls")
        
        return filtered
    
    # ========================================================================
    # STAGE 5: ADJACENT WALL MERGING
    # ========================================================================
    
    def _merge_adjacent_walls(self, walls: List[WallSegment]) -> List[WallSegment]:
        """
        Merge adjacent walls that overlap in XY plane.
        
        Based on: incremental_reconstruction_adaptive_fixed.py
        region_growing_segmenter.py merge_adjacent_bboxes
        
        Args:
            walls: List of walls
            
        Returns:
            Merged walls
        """
        if len(walls) < 2:
            return walls
        
        merged = []
        visited = set()
        
        for i, wall_a in enumerate(walls):
            if i in visited:
                continue
            
            # Start merge group with current wall
            current_merge = wall_a
            visited.add(i)
            merge_count = 1
            
            # Check all other walls
            for j in range(i + 1, len(walls)):
                if j in visited:
                    continue
                
                wall_b = walls[j]
                
                # Check if walls are adjacent
                if self._are_walls_adjacent(current_merge, wall_b):
                    # Merge bounding boxes
                    current_merge = self._merge_two_walls(current_merge, wall_b)
                    visited.add(j)
                    merge_count += 1
            
            if merge_count > 1:
                logger.debug(f"    Merged {merge_count} adjacent walls")
                current_merge.refinement_applied.append("adjacent_merged")
            
            merged.append(current_merge)
        
        if len(merged) < len(walls):
            logger.info(f"  Adjacent merging: {len(walls)} → {len(merged)} walls")
        
        return merged
    
    def _are_walls_adjacent(self, wall1: WallSegment, wall2: WallSegment) -> bool:
        """
        Check if two walls are adjacent (overlapping in XY, Z-aligned).
        
        Args:
            wall1, wall2: Walls to check
            
        Returns:
            True if adjacent
        """
        # Check Z-alignment
        z_diff = abs(wall1.z_min - wall2.z_min)
        if z_diff > self.config.adjacent_z_tolerance:
            return False
        
        # Calculate bounding boxes in XY plane
        bbox1_min, bbox1_max = self._get_wall_bbox_2d(wall1)
        bbox2_min, bbox2_max = self._get_wall_bbox_2d(wall2)
        
        # Check overlap in XY
        overlap_x = (bbox1_min[0] <= bbox2_max[0]) and (bbox1_max[0] >= bbox2_min[0])
        overlap_y = (bbox1_min[1] <= bbox2_max[1]) and (bbox1_max[1] >= bbox2_min[1])
        
        return overlap_x and overlap_y
    
    def _get_wall_bbox_2d(self, wall: WallSegment) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get 2D bounding box (XY plane) for a wall.
        
        Args:
            wall: Wall segment
            
        Returns:
            Tuple of (min_point, max_point) in XY
        """
        # Get all 4 corners of wall rectangle in XY plane
        p1, p2 = wall.boundary_line_2d
        offset = wall.normal_2d * (wall.thickness / 2.0)
        
        corners = np.array([
            p1 + offset,
            p1 - offset,
            p2 + offset,
            p2 - offset
        ])
        
        min_point = corners.min(axis=0)
        max_point = corners.max(axis=0)
        
        return min_point, max_point
    
    def _merge_two_walls(self, wall1: WallSegment, wall2: WallSegment) -> WallSegment:
        """
        Merge two adjacent walls.
        
        Args:
            wall1, wall2: Walls to merge
            
        Returns:
            Merged wall
        """
        # Combine points
        all_points = np.vstack([wall1.points, wall2.points])
        all_indices = np.concatenate([wall1.point_indices, wall2.point_indices])
        
        # Calculate combined bounding box
        bbox1_min, bbox1_max = self._get_wall_bbox_2d(wall1)
        bbox2_min, bbox2_max = self._get_wall_bbox_2d(wall2)
        
        combined_min = np.minimum(bbox1_min, bbox2_min)
        combined_max = np.maximum(bbox1_max, bbox2_max)
        
        # Create new boundary (simplified - use average orientation)
        center = (combined_min + combined_max) / 2
        
        if wall1.orientation == "X-aligned":
            new_boundary = np.array([
                [combined_min[0], center[1]],
                [combined_max[0], center[1]]
            ])
        else:
            new_boundary = np.array([
                [center[0], combined_min[1]],
                [center[0], combined_max[1]]
            ])
        
        # Combined properties
        merged_thickness = (wall1.thickness + wall2.thickness) / 2
        merged_height = (wall1.height + wall2.height) / 2
        merged_z_min = min(wall1.z_min, wall2.z_min)
        merged_z_max = max(wall1.z_max, wall2.z_max)
        merged_length = np.linalg.norm(new_boundary[1] - new_boundary[0])
        
        merged_wall = WallSegment(
            wall_id=wall1.wall_id,
            points=all_points,
            point_indices=all_indices,
            normal_2d=wall1.normal_2d,
            orientation=wall1.orientation,
            thickness=merged_thickness,
            height=merged_height,
            z_min=merged_z_min,
            z_max=merged_z_max,
            boundary_line_2d=new_boundary,
            length=merged_length,
            num_points=len(all_points),
            refinement_applied=wall1.refinement_applied.copy()
        )
        
        return merged_wall


    # ========================================================================
    # STAGE 6: WALL CONNECTIVITY ANALYSIS (from research paper)
    # ========================================================================
    
    def _analyze_wall_connectivity(self, walls: List[WallSegment]) -> List[WallSegment]:
        """
        Analyze wall connectivity and merge connected segments forming L/T junctions.
        
        Based on Ibrahim et al. 2023 paper:
        - Build adjacency graph of walls
        - Detect L-shaped and T-shaped junctions  
        - Merge walls that form continuous boundaries
        
        Args:
            walls: List of wall segments
            
        Returns:
            Walls with connected segments merged
        """
        if len(walls) < 2:
            return walls
        
        # Build connectivity graph
        connections = self._build_wall_graph(walls)
        
        # Merge connected walls
        merged_walls = []
        processed = set()
        
        for i, wall in enumerate(walls):
            if i in processed:
                continue
            
            # Find all walls connected to this one
            connected_group = self._find_connected_group(i, walls, connections)
            
            if len(connected_group) > 1:
                # Check if they should be merged (form continuous wall)
                if self._should_merge_connected(connected_group, walls):
                    merged_wall = self._merge_connected_walls([walls[j] for j in connected_group])
                    merged_walls.append(merged_wall)
                    processed.update(connected_group)
                    logger.debug(f"  Merged {len(connected_group)} connected walls")
                else:
                    # Keep separate (perpendicular walls)
                    for j in connected_group:
                        merged_walls.append(walls[j])
                        processed.add(j)
            else:
                merged_walls.append(wall)
                processed.add(i)
        
        return merged_walls
    
    def _build_wall_graph(self, walls: List[WallSegment]) -> dict:
        """Build adjacency graph based on endpoint proximity."""
        connections = {i: [] for i in range(len(walls))}
        connection_threshold = 0.5  # 50cm
        
        for i, wall1 in enumerate(walls):
            for j, wall2 in enumerate(walls):
                if i >= j:
                    continue
                
                endpoints1 = wall1.boundary_line_2d
                endpoints2 = wall2.boundary_line_2d
                
                for pt1 in endpoints1:
                    for pt2 in endpoints2:
                        if np.linalg.norm(pt1 - pt2) < connection_threshold:
                            connections[i].append(j)
                            connections[j].append(i)
                            break
        
        return connections
    
    def _find_connected_group(self, start_idx: int, walls: List[WallSegment], 
                             connections: dict) -> List[int]:
        """Find all walls connected to starting wall using DFS."""
        visited = set()
        stack = [start_idx]
        
        while stack:
            idx = stack.pop()
            if idx in visited:
                continue
            visited.add(idx)
            
            for neighbor in connections[idx]:
                if neighbor not in visited and walls[idx].orientation == walls[neighbor].orientation:
                    stack.append(neighbor)
        
        return list(visited)
    
    def _should_merge_connected(self, connected_indices: List[int], 
                               walls: List[WallSegment]) -> bool:
        """Check if connected walls should merge (same orientation)."""
        if len(connected_indices) < 2:
            return False
        orientations = set(walls[i].orientation for i in connected_indices)
        return len(orientations) == 1
    
    def _merge_connected_walls(self, wall_group: List[WallSegment]) -> WallSegment:
        """Merge connected walls into single segment."""
        all_points = np.vstack([w.points for w in wall_group])
        all_indices = np.concatenate([w.point_indices for w in wall_group])
        largest = max(wall_group, key=lambda w: w.num_points)
        
        # Calculate new boundaries
        if largest.orientation == "X-aligned":
            x_coords = all_points[:, 0]
            y_pos = np.mean(all_points[:, 1])
            boundary = np.array([[x_coords.min(), y_pos], [x_coords.max(), y_pos]])
        else:
            y_coords = all_points[:, 1]
            x_pos = np.mean(all_points[:, 0])
            boundary = np.array([[x_pos, y_coords.min()], [x_pos, y_coords.max()]])
        
        merged = WallSegment(
            wall_id=largest.wall_id,
            points=all_points,
            point_indices=all_indices,
            normal_2d=largest.normal_2d,
            orientation=largest.orientation,
            thickness=np.mean([w.thickness for w in wall_group]),
            height=np.mean([w.height for w in wall_group]),
            z_min=min(w.z_min for w in wall_group),
            z_max=max(w.z_max for w in wall_group),
            boundary_line_2d=boundary,
            length=np.linalg.norm(boundary[1] - boundary[0]),
            num_points=len(all_points)
        )
        
        merged.is_merged = True
        merged.merged_from_ids = [w.wall_id for w in wall_group]
        merged.refinement_applied.append("connectivity_merge")
        
        return merged


# ============================================================================
# STANDALONE TESTING
# ============================================================================

if __name__ == "__main__":
    import sys
    import pickle
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    if len(sys.argv) < 2:
        print("Usage: python hybrid_wall_refiner.py <wall_segments.pkl> [output_refined.pkl]")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "wall_segments_refined.pkl"
    
    print(f"\n{'='*60}")
    print("HybridBIM Wall Refiner - Standalone Test")
    print(f"{'='*60}\n")
    
    # Load wall segments
    print(f"Loading: {input_file}")
    with open(input_file, 'rb') as f:
        walls = pickle.load(f)
    
    print(f"Loaded: {len(walls)} wall segments\n")
    
    # Create refiner with default config
    config = WallRefinementConfig()
    refiner = HybridWallRefiner(config)
    
    # Run refinement
    refined_walls = refiner.refine_walls(walls)
    
    # Save output
    print(f"\nSaving refined walls to: {output_file}")
    with open(output_file, 'wb') as f:
        pickle.dump(refined_walls, f)
    
    print("\n" + "="*60)
    print("REFINEMENT TEST COMPLETE")
    print(f"Refined walls: {len(refined_walls)} (from {len(walls)} initial)")
    print("="*60 + "\n")

