#!/usr/bin/env python3
"""
HybridBIM Output Manager Module
=================================
Handles all output generation, exports, and visualization.

Features:
- Point cloud exports (PLY format)
- Metadata exports (JSON, pickle)
- Open3D visualization with color-coded walls
- Statistics logging
- Performance metrics tracking

Based on:
- Incremental reconstruction export strategy
- region_growing_segmenter.py visualization

Author: HybridBIM System
Date: 2025-11-25
"""

import numpy as np
import open3d as o3d
from pathlib import Path
from typing import List, Optional
import json
import pickle
import logging
from datetime import datetime

from hybrid_config import (
    OutputConfig,
    WallSegment,
    ProcessedData,
    ReconstructionMetadata
)


# ============================================================================
# LOGGING SETUP
# ============================================================================

logger = logging.getLogger(__name__)


# ============================================================================
# HYBRID OUTPUT MANAGER CLASS
# ============================================================================

class HybridOutputManager:
    """
    Manages all output generation and exports.
    
    Based on:
    - Incremental reconstruction output strategy
    - region_growing_segmenter.py visualization
    """
    
    def __init__(self, output_dir: Path, config: OutputConfig):
        """
        Initialize output manager.
        
        Args:
            output_dir: Base output directory
            config: OutputConfig instance
        """
        self.output_dir = Path(output_dir)
        self.config = config
        
        # Create subdirectories
        self.point_clouds_dir = self.output_dir / "point_clouds"
        self.metadata_dir = self.output_dir / "metadata"
        self.ifc_dir = self.output_dir / "ifc"
        self.logs_dir = self.output_dir / "logs"
        
        # Create directories
        for directory in [self.point_clouds_dir, self.metadata_dir, 
                         self.ifc_dir, self.logs_dir]:
            directory.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"HybridOutputManager initialized")
        logger.info(f"Output directory: {self.output_dir}")
        
        # Initialize performance log
        if self.config.log_performance_metrics:
            self.performance_log_path = self.logs_dir / "performance_metrics.csv"
            self._init_performance_log()
    
    def _init_performance_log(self):
        """Initialize CSV log for performance metrics."""
        if not self.performance_log_path.exists():
            with open(self.performance_log_path, 'w') as f:
                f.write("iteration,timestamp,preprocessing_sec,segmentation_sec,"
                       "refinement_sec,ifc_sec,total_sec,points_processed,"
                       "walls_detected,walls_refined\n")
    
    # ========================================================================
    # POINT CLOUD EXPORTS
    # ========================================================================
    
    def export_global_raw(
        self,
        pcd: o3d.geometry.PointCloud,
        iteration: int
    ) -> Optional[Path]:
        """
        Export global raw point cloud (5cm voxel, all points).
        
        Args:
            pcd: Point cloud
            iteration: Iteration number
            
        Returns:
            Output path or None if export disabled
        """
        if not self.config.export_global_raw_ply:
            return None
        
        output_path = self.point_clouds_dir / f"global_raw_iter_{iteration:03d}.ply"
        
        logger.debug(f"Exporting global raw: {output_path}")
        o3d.io.write_point_cloud(str(output_path), pcd)
        
        logger.info(f"Exported global_raw: {len(pcd.points):,} points → {output_path.name}")
        
        return output_path
    
    def export_global_vert(
        self,
        pcd: o3d.geometry.PointCloud,
        iteration: int
    ) -> Optional[Path]:
        """
        Export global vertical point cloud (2cm voxel, walls-only).
        
        Args:
            pcd: Point cloud
            iteration: Iteration number
            
        Returns:
            Output path or None if export disabled
        """
        if not self.config.export_global_vert_ply:
            return None
        
        output_path = self.point_clouds_dir / f"global_vert_iter_{iteration:03d}.ply"
        
        logger.debug(f"Exporting global vert: {output_path}")
        o3d.io.write_point_cloud(str(output_path), pcd)
        
        logger.info(f"Exported global_vert: {len(pcd.points):,} points → {output_path.name}")
        
        return output_path
    
    def export_debug_preprocessed(
        self,
        pcd: o3d.geometry.PointCloud,
        iteration: int,
        label: str = "preprocessed"
    ) -> Optional[Path]:
        """
        Export debug point cloud (intermediate preprocessing step).
        
        Args:
            pcd: Point cloud
            iteration: Iteration number
            label: Debug label
            
        Returns:
            Output path or None if export disabled
        """
        if not self.config.export_debug_preprocessed_ply:
            return None
        
        output_path = self.point_clouds_dir / f"debug_{label}_iter_{iteration:03d}.ply"
        
        logger.debug(f"Exporting debug {label}: {output_path}")
        o3d.io.write_point_cloud(str(output_path), pcd)
        
        logger.debug(f"Exported debug_{label}: {len(pcd.points):,} points → {output_path.name}")
        
        return output_path
    
    def export_per_wall_clouds(
        self,
        walls: List[WallSegment],
        iteration: int
    ) -> Optional[List[Path]]:
        """
        Export individual point cloud for each wall.
        
        Args:
            walls: List of wall segments
            iteration: Iteration number
            
        Returns:
            List of output paths or None if export disabled
        """
        if not self.config.export_per_wall_ply:
            return None
        
        output_paths = []
        
        for wall in walls:
            output_path = self.point_clouds_dir / f"wall_{wall.wall_id:03d}_iter_{iteration:03d}.ply"
            
            # Create point cloud from wall points
            wall_pcd = o3d.geometry.PointCloud()
            wall_pcd.points = o3d.utility.Vector3dVector(wall.points)
            
            o3d.io.write_point_cloud(str(output_path), wall_pcd)
            output_paths.append(output_path)
        
        logger.info(f"Exported {len(walls)} per-wall point clouds")
        
        return output_paths
    
    # ========================================================================
    # METADATA EXPORTS
    # ========================================================================
    
    def export_wall_metadata_json(
        self,
        walls: List[WallSegment],
        iteration: int,
        metadata: Optional[ReconstructionMetadata] = None
    ) -> Optional[Path]:
        """
        Export wall metadata as human-readable JSON.
        
        Args:
            walls: List of wall segments
            iteration: Iteration number
            metadata: Optional reconstruction metadata
            
        Returns:
            Output path or None if export disabled
        """
        if not self.config.export_json_metadata:
            return None
        
        output_path = self.metadata_dir / f"walls_iter_{iteration:03d}.json"
        
        # Build JSON data
        json_data = {
            'iteration': iteration,
            'timestamp': datetime.now().isoformat(),
            'total_walls': len(walls),
            'walls': [wall.to_dict() for wall in walls]
        }
        
        # Add reconstruction metadata if provided
        if metadata:
            json_data['reconstruction_metadata'] = metadata.to_dict()
        
        # Add summary statistics
        if walls:
            json_data['summary'] = {
                'x_aligned': sum(1 for w in walls if w.orientation == "X-aligned"),
                'y_aligned': sum(1 for w in walls if w.orientation == "Y-aligned"),
                'total_points': sum(w.num_points for w in walls),
                'avg_height': float(np.mean([w.height for w in walls])),
                'avg_length': float(np.mean([w.length for w in walls])),
                'avg_thickness': float(np.mean([w.thickness for w in walls])),
                'min_height': float(np.min([w.height for w in walls])),
                'max_height': float(np.max([w.height for w in walls])),
                'total_length': float(np.sum([w.length for w in walls]))
            }
        
        # Write JSON
        with open(output_path, 'w') as f:
            json.dump(json_data, f, indent=2)
        
        logger.info(f"Exported wall metadata JSON: {output_path.name}")
        
        return output_path
    
    def export_wall_segments_pickle(
        self,
        walls: List[WallSegment],
        iteration: int,
        metadata: Optional[ReconstructionMetadata] = None
    ) -> Optional[Path]:
        """
        Export wall segments as pickle (full objects with NumPy arrays).
        
        Args:
            walls: List of wall segments
            iteration: Iteration number
            metadata: Optional reconstruction metadata
            
        Returns:
            Output path or None if export disabled
        """
        if not self.config.export_pickle:
            return None
        
        output_path = self.metadata_dir / f"walls_iter_{iteration:03d}.pkl"
        
        # Build pickle data
        pickle_data = {
            'walls': walls,
            'iteration': iteration,
            'timestamp': datetime.now().isoformat(),
            'metadata': metadata,
            'version': '1.0'
        }
        
        # Write pickle
        with open(output_path, 'wb') as f:
            pickle.dump(pickle_data, f)
        
        logger.info(f"Exported wall segments pickle: {output_path.name}")
        
        return output_path
    
    # ========================================================================
    # VISUALIZATION
    # ========================================================================
    
    def visualize_walls_with_bboxes(
        self,
        pcd: o3d.geometry.PointCloud,
        walls: List[WallSegment],
        show_points: bool = True,
        show_bboxes: bool = True
    ) -> None:
        """
        Visualize point cloud with color-coded wall segments and bounding boxes.
        
        Based on: region_growing_segmenter.py visualize_results
        
        Args:
            pcd: Full point cloud
            walls: List of wall segments
            show_points: Show colored points
            show_bboxes: Show wall bounding boxes
        """
        if not self.config.enable_visualization:
            return
        
        logger.info("Launching visualization...")
        
        geometries = []
        
        # === Color-coded points ===
        if show_points:
            points = np.asarray(pcd.points)
            colors = np.full_like(points, 0.7)  # Default gray
            
            # Color each wall's points
            wall_colors = [
                [1.0, 0.0, 0.0],  # Red
                [0.0, 1.0, 0.0],  # Green
                [0.0, 0.0, 1.0],  # Blue
                [1.0, 1.0, 0.0],  # Yellow
                [1.0, 0.0, 1.0],  # Magenta
                [0.0, 1.0, 1.0],  # Cyan
            ]
            
            for i, wall in enumerate(walls):
                color = wall_colors[i % len(wall_colors)]
                colors[wall.point_indices] = color
            
            # Create colored point cloud
            vis_pcd = o3d.geometry.PointCloud()
            vis_pcd.points = o3d.utility.Vector3dVector(points)
            vis_pcd.colors = o3d.utility.Vector3dVector(colors)
            
            geometries.append(vis_pcd)
        
        # === Wall bounding boxes ===
        if show_bboxes:
            bboxes = self.create_wall_bounding_boxes(walls)
            geometries.extend(bboxes)
        
        # Launch viewer
        logger.info(f"Displaying {len(geometries)} geometries...")
        o3d.visualization.draw_geometries(
            geometries,
            window_name="HybridBIM - Wall Segmentation",
            width=1280,
            height=720
        )
    
    def create_wall_bounding_boxes(
        self,
        walls: List[WallSegment]
    ) -> List[o3d.geometry.LineSet]:
        """
        Create Open3D LineSet bounding boxes for walls.
        
        Based on: region_growing_segmenter.py visualization
        
        Args:
            walls: List of wall segments
            
        Returns:
            List of LineSet objects
        """
        bboxes = []
        
        # Edge connections for box (12 edges)
        edges = [
            [0, 1], [1, 2], [2, 3], [3, 0],  # Bottom face
            [4, 5], [5, 6], [6, 7], [7, 4],  # Top face
            [0, 4], [1, 5], [2, 6], [3, 7]   # Vertical edges
        ]
        
        for wall in walls:
            # Calculate 8 corner points
            p1, p2 = wall.boundary_line_2d
            offset = wall.normal_2d * (wall.thickness / 2.0)
            
            corners = [
                [p1[0] + offset[0], p1[1] + offset[1], wall.z_min],
                [p2[0] + offset[0], p2[1] + offset[1], wall.z_min],
                [p2[0] - offset[0], p2[1] - offset[1], wall.z_min],
                [p1[0] - offset[0], p1[1] - offset[1], wall.z_min],
                [p1[0] + offset[0], p1[1] + offset[1], wall.z_max],
                [p2[0] + offset[0], p2[1] + offset[1], wall.z_max],
                [p2[0] - offset[0], p2[1] - offset[1], wall.z_max],
                [p1[0] - offset[0], p1[1] - offset[1], wall.z_max]
            ]
            
            # Create LineSet
            line_set = o3d.geometry.LineSet()
            line_set.points = o3d.utility.Vector3dVector(corners)
            line_set.lines = o3d.utility.Vector2iVector(edges)
            line_set.paint_uniform_color([1.0, 0.0, 0.0])  # Red boxes
            
            bboxes.append(line_set)
        
        return bboxes
    
    # ========================================================================
    # STATISTICS LOGGING
    # ========================================================================
    
    def log_iteration_stats(
        self,
        iteration: int,
        metadata: ReconstructionMetadata
    ) -> None:
        """
        Log iteration statistics to console and file.
        
        Args:
            iteration: Iteration number
            metadata: Reconstruction metadata
        """
        logger.info("=" * 60)
        logger.info(f"ITERATION {iteration} STATISTICS")
        logger.info("=" * 60)
        logger.info(f"Input file: {metadata.input_file}")
        logger.info(f"Timestamp: {metadata.timestamp}")
        logger.info("")
        logger.info("Point Cloud:")
        logger.info(f"  Loaded: {metadata.total_points_loaded:,}")
        logger.info(f"  After downsample: {metadata.total_points_after_downsample:,}")
        logger.info(f"  After preprocessing: {metadata.total_points_after_preprocessing:,}")
        
        if metadata.icp_applied:
            logger.info("")
            logger.info("ICP Registration:")
            logger.info(f"  Fitness: {metadata.icp_fitness:.4f}")
            logger.info(f"  RMSE: {metadata.icp_rmse:.4f}m")
        
        logger.info("")
        logger.info("Wall Detection:")
        logger.info(f"  Initial walls: {metadata.walls_detected}")
        logger.info(f"  After refinement: {metadata.walls_after_refinement}")
        
        logger.info("")
        logger.info("Processing Time:")
        logger.info(f"  Preprocessing: {metadata.preprocessing_time_sec:.2f}s")
        logger.info(f"  Segmentation: {metadata.segmentation_time_sec:.2f}s")
        logger.info(f"  Refinement: {metadata.refinement_time_sec:.2f}s")
        logger.info(f"  IFC generation: {metadata.ifc_generation_time_sec:.2f}s")
        logger.info(f"  Total: {metadata.total_time_sec:.2f}s")
        logger.info("=" * 60)
    
    def log_performance_metrics(
        self,
        iteration: int,
        metadata: ReconstructionMetadata
    ) -> None:
        """
        Append performance metrics to CSV log.
        
        Args:
            iteration: Iteration number
            metadata: Reconstruction metadata
        """
        if not self.config.log_performance_metrics:
            return
        
        with open(self.performance_log_path, 'a') as f:
            f.write(f"{iteration},{metadata.timestamp},"
                   f"{metadata.preprocessing_time_sec:.3f},"
                   f"{metadata.segmentation_time_sec:.3f},"
                   f"{metadata.refinement_time_sec:.3f},"
                   f"{metadata.ifc_generation_time_sec:.3f},"
                   f"{metadata.total_time_sec:.3f},"
                   f"{metadata.total_points_after_preprocessing},"
                   f"{metadata.walls_detected},"
                   f"{metadata.walls_after_refinement}\n")
    
    def save_reconstruction_summary(
        self,
        total_iterations: int,
        final_walls: List[WallSegment]
    ) -> None:
        """
        Save final reconstruction summary.
        
        Args:
            total_iterations: Total number of iterations
            final_walls: Final list of walls
        """
        summary_path = self.output_dir / "reconstruction_summary.txt"
        
        with open(summary_path, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("HybridBIM Reconstruction Summary\n")
            f.write("=" * 60 + "\n\n")
            
            f.write(f"Total Iterations: {total_iterations}\n")
            f.write(f"Final Walls: {len(final_walls)}\n\n")
            
            if final_walls:
                f.write("Wall Statistics:\n")
                f.write(f"  X-aligned: {sum(1 for w in final_walls if w.orientation == 'X-aligned')}\n")
                f.write(f"  Y-aligned: {sum(1 for w in final_walls if w.orientation == 'Y-aligned')}\n")
                f.write(f"  Total points: {sum(w.num_points for w in final_walls):,}\n")
                f.write(f"  Average height: {np.mean([w.height for w in final_walls]):.2f}m\n")
                f.write(f"  Average length: {np.mean([w.length for w in final_walls]):.2f}m\n")
                f.write(f"  Average thickness: {np.mean([w.thickness for w in final_walls]):.2f}m\n")
                f.write(f"  Total perimeter: {sum(w.length for w in final_walls):.2f}m\n\n")
                
                f.write("Individual Walls:\n")
                for wall in final_walls:
                    f.write(f"  Wall {wall.wall_id:03d}: {wall.orientation}, "
                           f"L={wall.length:.2f}m, H={wall.height:.2f}m, T={wall.thickness:.2f}m, "
                           f"{wall.num_points:,} points\n")
            
            f.write("\n" + "=" * 60 + "\n")
            f.write(f"Summary saved: {datetime.now().isoformat()}\n")
            f.write("=" * 60 + "\n")
        
        logger.info(f"Saved reconstruction summary: {summary_path}")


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
    
    if len(sys.argv) < 3:
        print("Usage: python hybrid_output_manager.py <walls.pkl> <output_dir>")
        sys.exit(1)
    
    input_file = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    
    print(f"\n{'='*60}")
    print("HybridBIM Output Manager - Standalone Test")
    print(f"{'='*60}\n")
    
    # Load walls
    print(f"Loading: {input_file}")
    with open(input_file, 'rb') as f:
        data = pickle.load(f)
    
    if isinstance(data, dict):
        walls = data.get('walls', [])
    else:
        walls = data
    
    print(f"Loaded: {len(walls)} walls\n")
    
    # Create output manager
    config = OutputConfig()
    manager = HybridOutputManager(output_dir, config)
    
    # Export metadata
    print("Exporting metadata...")
    manager.export_wall_metadata_json(walls, iteration=1)
    manager.export_wall_segments_pickle(walls, iteration=1)
    
    # Create summary
    print("Creating summary...")
    manager.save_reconstruction_summary(total_iterations=1, final_walls=walls)
    
    print("\n" + "="*60)
    print("OUTPUT MANAGER TEST COMPLETE")
    print(f"Output directory: {output_dir}")
    print("="*60 + "\n")

