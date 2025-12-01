#!/usr/bin/env python3
"""
HybridBIM Main Orchestrator
=============================
Real-time wall reconstruction with every-3-frames processing.

Architecture:
- File watcher pattern (monitors directory every 5s)
- Point-to-plane ICP registration per batch
- Dual point clouds: global_raw (5cm) + global_vert (2cm)
- Every-3-frames trigger for segmentation/refinement/IFC
- AI parametric optimization on final save only

Based on:
- live_bim.py (file watcher, ICP, every-3-frames)
- Full HybridBIM pipeline integration

Author: HybridBIM System
Date: 2025-11-25
"""

import numpy as np
import open3d as o3d
from pathlib import Path
from typing import Optional, List, Tuple
import time
import logging
import argparse
from datetime import datetime
import sys

from hybrid_config import (
    HybridBIMConfig,
    PreprocessingConfig,
    WallSegmentationConfig,
    WallRefinementConfig,
    ICPConfig,
    OutputConfig,
    ReconstructionMetadata,
    WallSegment
)
from hybrid_preprocessor import HybridPreprocessor
from hybrid_wall_refiner import HybridWallRefiner
from hybrid_ifc_generator import HybridIFCGenerator
from hybrid_output_manager import HybridOutputManager
from hybrid_advanced_ransac_detector import AdvancedRANSACDetector
from hybrid_sonata_postprocessor import SonataPostProcessor, SONATA_AVAILABLE

# Import visualization functionality
import sys
sys.path.insert(0, str(Path(__file__).parent))
try:
    from visualize_ransac_outputs import create_bounding_box_lineset, load_wall_metadata
    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("Visualization module not available")


# ============================================================================
# LOGGING SETUP
# ============================================================================

logger = logging.getLogger(__name__)


# ============================================================================
# HYBRID BIM RECONSTRUCTOR CLASS
# ============================================================================

class HybridBIMReconstructor:
    """
    Main orchestrator for HybridBIM real-time reconstruction.
    
    Combines:
    - Live BIM: File watcher, ICP, every-3-frames trigger
    - Incremental: Adaptive preprocessing, histogram segmentation, refinement
    - AI Parametric: Optimization on final save
    """
    
    def __init__(self, config: HybridBIMConfig):
        """
        Initialize reconstructor with configuration.
        
        Args:
            config: HybridBIMConfig instance
        """
        self.config = config
        
        # Initialize modules
        logger.info("Initializing HybridBIM modules...")
        
        self.preprocessor = HybridPreprocessor(config.preprocessing)
        self.ransac_detector = AdvancedRANSACDetector(config.segmentation)
        self.refiner = HybridWallRefiner(config.refinement)
        self.ifc_generator = HybridIFCGenerator(ifc_schema=config.output.ifc_schema)
        self.output_manager = HybridOutputManager(
            config.output_directory,
            config.output
        )
        
        # Initialize Sonata post-processor (if enabled and available)
        self.sonata_processor = None
        if config.output.enable_sonata_postprocessing:
            if SONATA_AVAILABLE:
                try:
                    self.sonata_processor = SonataPostProcessor(
                        device=config.output.sonata_device,
                        subsample_distance=config.output.sonata_subsample_distance,
                        normal_knn=config.output.sonata_normal_knn
                    )
                    logger.info("Sonata post-processor initialized")
                except Exception as e:
                    logger.warning(f"Failed to initialize Sonata: {e}")
                    self.sonata_processor = None
            else:
                logger.warning("Sonata not available - semantic segmentation disabled")
        
        # State tracking
        self.iteration = 0
        self.frame_count = 0
        self.processed_files = set()
        
        # Global point clouds (dual cloud strategy from Live BIM)
        self.global_raw: Optional[o3d.geometry.PointCloud] = None  # 5cm, for ICP
        self.global_vert: Optional[o3d.geometry.PointCloud] = None  # 2cm, for segmentation
        
        # Latest walls (for final optimization)
        self.latest_walls: List[WallSegment] = []
        
        logger.info("HybridBIM Reconstructor initialized")
        logger.info(f"Watch directory: {config.watch_directory}")
        logger.info(f"Output directory: {config.output_directory}")
        logger.info(f"Update frequency: Every {config.output.update_every_n_frames} frames")
        logger.info(f"Advanced RANSAC enabled: True")
        logger.info(f"Sonata post-processing: {self.sonata_processor is not None}")
    
    # ========================================================================
    # MAIN EXECUTION MODES
    # ========================================================================
    
    def run_file_watcher(self) -> None:
        """
        Run in file watcher mode (continuous monitoring).
        
        Based on: live_bim.py file watcher pattern
        Monitors directory every 5 seconds for new PLY files.
        """
        logger.info("=" * 60)
        logger.info("STARTING FILE WATCHER MODE")
        logger.info("=" * 60)
        logger.info(f"Monitoring: {self.config.watch_directory}")
        logger.info("Press Ctrl+C to stop...")
        logger.info("")
        
        try:
            while True:
                # Scan for new PLY files
                ply_files = sorted(self.config.watch_directory.glob("*.ply"))
                
                # Process new files
                for ply_file in ply_files:
                    if ply_file not in self.processed_files:
                        logger.info(f"\n{'='*60}")
                        logger.info(f"NEW FILE DETECTED: {ply_file.name}")
                        logger.info(f"{'='*60}")
                        
                        self.process_batch(ply_file)
                        self.processed_files.add(ply_file)
                
                # Wait before next scan
                time.sleep(5.0)
                
        except KeyboardInterrupt:
            logger.info("\n\nFile watcher stopped by user")
            self._finalize_reconstruction()
    
    def run_batch_mode(self, input_files: List[Path]) -> None:
        """
        Run in batch mode (process all files at once).
        
        Args:
            input_files: List of PLY files to process
        """
        logger.info("=" * 60)
        logger.info("STARTING BATCH MODE")
        logger.info("=" * 60)
        logger.info(f"Files to process: {len(input_files)}")
        logger.info("")
        
        for i, ply_file in enumerate(input_files, 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"PROCESSING FILE {i}/{len(input_files)}: {ply_file.name}")
            logger.info(f"{'='*60}")
            
            is_last_file = (i == len(input_files))
            self.process_batch(ply_file, is_last_file)
        
        self._finalize_reconstruction()
    
    # ========================================================================
    # BATCH PROCESSING PIPELINE
    # ========================================================================
    
    def process_batch(self, ply_file: Path, is_last_file: bool = False) -> None:
        """
        Process a single point cloud batch.
        
        Pipeline:
        1. Load and downsample (5cm adaptive)
        2. ICP registration (if not first scan)
        3. Merge into global_raw
        4. Preprocess (3-phase vertical filtering)
        5. Merge into global_vert
        6. Every N frames OR last file: Segment, refine, generate IFC
        
        Args:
            ply_file: Path to PLY file
            is_last_file: Whether this is the last file in batch
        """
        self.iteration += 1
        self.frame_count += 1
        
        iteration_start_time = time.time()
        
        # Create metadata
        metadata = ReconstructionMetadata(
            iteration=self.iteration,
            timestamp=datetime.now().isoformat(),
            input_file=str(ply_file.name)
        )
        
        # === STAGE 1: LOAD AND DOWNSAMPLE ===
        logger.info(f"\n[Iteration {self.iteration}] Loading: {ply_file.name}")
        
        try:
            pcd = o3d.io.read_point_cloud(str(ply_file))
            if pcd.is_empty():
                logger.error(f"Empty point cloud: {ply_file}")
                return
        except Exception as e:
            logger.error(f"Failed to load point cloud: {e}")
            return
        
        metadata.total_points_loaded = len(pcd.points)
        logger.info(f"  Loaded: {metadata.total_points_loaded:,} points")
        
        # Adaptive downsample (5cm for raw cloud)
        pcd_downsampled = pcd.voxel_down_sample(self.config.preprocessing.voxel_size_dense)
        metadata.total_points_after_downsample = len(pcd_downsampled.points)
        logger.info(f"  Downsampled (5cm): {metadata.total_points_after_downsample:,} points")
        
        # === STAGE 2: ICP REGISTRATION ===
        if self.global_raw is not None:
            logger.info(f"  ICP registration...")
            registration_start = time.time()
            
            transformation, fitness, rmse = self._register_with_icp(
                pcd_downsampled,
                self.global_raw
            )
            
            metadata.icp_applied = True
            metadata.icp_fitness = fitness
            metadata.icp_rmse = rmse
            
            logger.info(f"    Fitness: {fitness:.4f}, RMSE: {rmse:.4f}m "
                       f"({time.time() - registration_start:.2f}s)")
            
            # Apply transformation
            pcd_downsampled.transform(transformation)
        else:
            logger.info(f"  ICP registration: SKIPPED (first scan)")
            metadata.icp_applied = False
        
        # === STAGE 3: MERGE INTO GLOBAL_RAW ===
        if self.global_raw is None:
            self.global_raw = pcd_downsampled
            logger.info(f"  Initialized global_raw: {len(self.global_raw.points):,} points")
        else:
            # Merge and downsample
            self.global_raw += pcd_downsampled
            self.global_raw = self.global_raw.voxel_down_sample(
                self.config.preprocessing.voxel_size_dense
            )
            logger.info(f"  Merged into global_raw: {len(self.global_raw.points):,} points")
        
        # Determine if segmentation should run this iteration
        should_segment = (self.frame_count % self.config.output.update_every_n_frames == 0) or is_last_file
        
        # === STAGE 4: PREPROCESSING ===
        logger.info(f"  Preprocessing (3-phase vertical filtering)...")
        preprocessing_start = time.time()
        
        processed_data = self.preprocessor.preprocess(o3d.geometry.PointCloud(self.global_raw))
        
        metadata.preprocessing_time_sec = time.time() - preprocessing_start
        metadata.total_points_after_preprocessing = len(processed_data.wall_points)
        
        logger.info(f"    Wall points: {metadata.total_points_after_preprocessing:,} "
                   f"({metadata.preprocessing_time_sec:.2f}s)")
        
        # Export global_raw AFTER preprocessing on segmentation triggers
        should_export_clouds = (self.iteration == 1) or should_segment
        if should_export_clouds and self.config.output.export_global_raw_ply:
            self.output_manager.export_global_raw(self.global_raw, self.iteration)
        metadata.total_points_after_preprocessing = len(processed_data.wall_points)
        
        logger.info(f"    Wall points: {metadata.total_points_after_preprocessing:,} "
                   f"({metadata.preprocessing_time_sec:.2f}s)")
        
        # === STAGE 5: MERGE INTO GLOBAL_VERT ===
        # Create point cloud from wall points
        wall_pcd = o3d.geometry.PointCloud()
        wall_pcd.points = o3d.utility.Vector3dVector(processed_data.wall_points)
        
        # Downsample to 2cm (finer for wall detail)
        wall_pcd = wall_pcd.voxel_down_sample(self.config.preprocessing.voxel_size_normal)
        
        if self.global_vert is None:
            self.global_vert = wall_pcd
        else:
            self.global_vert += wall_pcd
            self.global_vert = self.global_vert.voxel_down_sample(
                self.config.preprocessing.voxel_size_normal
            )
        
        logger.info(f"  Merged into global_vert: {len(self.global_vert.points):,} points (2cm)")
        
        # Export global_vert only when exporting raw clouds
        if should_export_clouds:
            self.output_manager.export_global_vert(self.global_vert, self.iteration)
        
        # === STAGE 6: RUN SEGMENTATION/REFINEMENT/IFC (IF TRIGGERED) ===
        if should_segment:
            logger.info(f"\n[TRIGGER] Frame {self.frame_count}: Running segmentation/refinement/IFC...")
            
            # Segmentation
            segmentation_start = time.time()
            walls = self._run_segmentation()
            metadata.segmentation_time_sec = time.time() - segmentation_start
            metadata.walls_detected = len(walls)
            
            # Refinement
            refinement_start = time.time()
            refined_walls = self._run_refinement(walls)
            metadata.refinement_time_sec = time.time() - refinement_start
            metadata.walls_after_refinement = len(refined_walls)
            
            # Store latest walls
            self.latest_walls = refined_walls
            
            # IFC generation
            ifc_start = time.time()
            self._generate_outputs(refined_walls, metadata)
            metadata.ifc_generation_time_sec = time.time() - ifc_start
            
        else:
            logger.info(f"\n[WAITING] Frame {self.frame_count}/{self.config.output.update_every_n_frames} "
                       f"(segmentation scheduled every {self.config.output.update_every_n_frames} frames)")
            
            # No segmentation, zero out times
            metadata.segmentation_time_sec = 0.0
            metadata.refinement_time_sec = 0.0
            metadata.ifc_generation_time_sec = 0.0
            metadata.walls_detected = 0
            metadata.walls_after_refinement = 0
        
        # === FINALIZE ===
        metadata.total_time_sec = time.time() - iteration_start_time
        
        # Log statistics
        self.output_manager.log_iteration_stats(self.iteration, metadata)
        self.output_manager.log_performance_metrics(self.iteration, metadata)
        
        logger.info(f"\n[Iteration {self.iteration}] Complete ({metadata.total_time_sec:.2f}s total)")
    
    # ========================================================================
    # ICP REGISTRATION (from Live BIM)
    # ========================================================================
    
    def _register_with_icp(
        self,
        source: o3d.geometry.PointCloud,
        target: o3d.geometry.PointCloud
    ) -> Tuple[np.ndarray, float, float]:
        """
        Register source to target using point-to-plane ICP.
        
        Based on: live_bim.py ICP registration
        
        Args:
            source: Source point cloud (new scan)
            target: Target point cloud (global map)
            
        Returns:
            Tuple of (transformation_matrix, fitness, rmse)
        """
        # Ensure both clouds have normals
        if not source.has_normals():
            source.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30)
            )
        
        if not target.has_normals():
            target.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30)
            )
        
        # Point-to-plane ICP
        result = o3d.pipelines.registration.registration_icp(
            source,
            target,
            max_correspondence_distance=self.config.icp.max_correspondence_distance,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=self.config.icp.max_iterations,
                relative_fitness=self.config.icp.relative_fitness,
                relative_rmse=self.config.icp.relative_rmse
            )
        )
        
        return result.transformation, result.fitness, result.inlier_rmse
    
    # ========================================================================
    # SEGMENTATION, REFINEMENT, OUTPUT
    # ========================================================================
    
    def _run_segmentation(self) -> List[WallSegment]:
        """
        Run wall segmentation using Advanced RANSAC detection.
        
        Returns:
            List of detected walls
        """
        logger.info("")
        logger.info("  Running Advanced RANSAC wall detection...")
        
        # Use advanced RANSAC detector
        walls = self.ransac_detector.detect_walls(self.global_vert)
        
        logger.info(f"  Advanced RANSAC detected {len(walls)} wall segments")
        
        return walls
    
    def _run_refinement(self, walls: List[WallSegment]) -> List[WallSegment]:
        """
        Run 5-stage wall refinement.
        
        Args:
            walls: Initial wall segments
            
        Returns:
            Refined walls
        """
        logger.info("")
        logger.info("  Running wall refinement...")
        
        refined_walls = self.refiner.refine_walls(walls)
        
        logger.info(f"  Refined to {len(refined_walls)} walls")
        
        return refined_walls
    
    def _generate_outputs(
        self,
        walls: List[WallSegment],
        metadata: ReconstructionMetadata
    ) -> None:
        """
        Generate all outputs (pickle, JSON, IFC).
        
        Args:
            walls: Refined walls
            metadata: Reconstruction metadata
        """
        logger.info("")
        logger.info("  Generating outputs...")
        
        # Export metadata
        self.output_manager.export_wall_metadata_json(walls, self.iteration, metadata)
        self.output_manager.export_wall_segments_pickle(walls, self.iteration, metadata)
        
        # Generate IFC (walls-only)
        if self.config.output.export_ifc:
            ifc_path = self.output_manager.ifc_dir / f"model_iter_{self.iteration:03d}.ifc"
            self.ifc_generator.generate_ifc(
                walls,
                ifc_path,
                project_name=f"HybridBIM Iteration {self.iteration}"
            )
        
        logger.info(f"  Outputs generated for iteration {self.iteration}")
    
    # ========================================================================
    # RANSAC VISUALIZATION
    # ========================================================================
    
    def _generate_ransac_visualizations(self) -> None:
        """
        Generate RANSAC bounding box visualizations.
        Creates 2D and 3D visualizations with bounding boxes overlaid on point clouds.
        """
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        
        bbox_dir = self.config.output_directory / "bounding_boxes"
        bbox_dir.mkdir(exist_ok=True)
        
        # Find the latest point cloud and metadata
        pcd_dir = self.config.output_directory / "point_clouds"
        metadata_dir = self.config.output_directory / "metadata"
        
        pcd_files = sorted(list(pcd_dir.glob("global_vert_iter_*.ply")))
        if not pcd_files:
            logger.warning("No point cloud files found for visualization")
            return
        
        pcd_path = pcd_files[-1]
        iter_num = pcd_path.stem.split('_')[-1]
        
        # Try matching metadata file
        metadata_path = metadata_dir / f"walls_iter_{iter_num}.json"
        if not metadata_path.exists():
            metadata_path = metadata_dir / "walls_iter_9999.json"
        
        if not metadata_path.exists():
            logger.warning(f"Metadata not found: {metadata_path}")
            return
        
        logger.info(f"Using point cloud: {pcd_path.name}")
        logger.info(f"Using metadata: {metadata_path.name}")
        
        # Load point cloud and metadata
        pcd = o3d.io.read_point_cloud(str(pcd_path))
        walls = load_wall_metadata(metadata_path)
        
        logger.info(f"Creating visualizations for {len(walls)} walls")
        
        # === 3D Visualization ===
        logger.info("Creating 3D visualization...")
        geometries = [pcd]
        for wall in walls:
            bbox_lineset = create_bounding_box_lineset(wall)
            geometries.append(bbox_lineset)
        
        vis_3d_path = bbox_dir / "visualization_3d.png"
        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False)
        for geom in geometries:
            vis.add_geometry(geom)
        vis.update_renderer()
        vis.capture_screen_image(str(vis_3d_path), do_render=True)
        vis.destroy_window()
        logger.info(f"Saved 3D visualization: {vis_3d_path}")
        
        # === 2D Top View ===
        logger.info("Creating 2D top view...")
        points = np.asarray(pcd.points)
        
        fig, ax = plt.subplots(figsize=(16, 12), dpi=150)
        ax.scatter(points[:, 0], points[:, 1], c='gray', s=0.1, alpha=0.3, label='Point Cloud')
        
        for i, wall in enumerate(walls):
            pos_2d = np.array(wall['position_2d'])
            endpoints = np.array(wall['boundary_endpoints'])
            thickness = wall['thickness']
            orientation = wall['orientation']
            
            if orientation == 'X-aligned':
                color = 'blue'
                x_min = min(endpoints[0][0], endpoints[1][0])
                x_max = max(endpoints[0][0], endpoints[1][0])
                y_min = pos_2d[1] - thickness / 2
                y_max = pos_2d[1] + thickness / 2
            else:  # Y-aligned
                color = 'red'
                y_min = min(endpoints[0][1], endpoints[1][1])
                y_max = max(endpoints[0][1], endpoints[1][1])
                x_min = pos_2d[0] - thickness / 2
                x_max = pos_2d[0] + thickness / 2
            
            width = x_max - x_min
            height = y_max - y_min
            rect = Rectangle((x_min, y_min), width, height,
                           linewidth=2, edgecolor=color, facecolor='none')
            ax.add_patch(rect)
            
            # Add wall ID
            center_x = (x_min + x_max) / 2
            center_y = (y_min + y_max) / 2
            ax.text(center_x, center_y, str(wall['wall_id']), 
                   fontsize=8, ha='center', va='center',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))
        
        ax.set_xlabel('X (m)', fontsize=12)
        ax.set_ylabel('Y (m)', fontsize=12)
        ax.set_title(f'RANSAC Wall Detection - Top View ({len(walls)} walls)', fontsize=14)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        vis_2d_path = bbox_dir / "visualization_2d_top.png"
        plt.savefig(vis_2d_path, bbox_inches='tight', dpi=150)
        plt.close()
        logger.info(f"Saved 2D top view: {vis_2d_path}")
        
        # Create summary file
        summary_path = bbox_dir / "wall_summary.txt"
        with open(summary_path, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("RANSAC Wall Detection Summary\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Total Walls: {len(walls)}\n")
            f.write(f"Point Cloud: {pcd_path.name}\n")
            f.write(f"Metadata: {metadata_path.name}\n\n")
            
            x_aligned = sum(1 for w in walls if w['orientation'] == 'X-aligned')
            y_aligned = sum(1 for w in walls if w['orientation'] == 'Y-aligned')
            f.write(f"X-aligned walls: {x_aligned}\n")
            f.write(f"Y-aligned walls: {y_aligned}\n\n")
            
            f.write("Individual Walls:\n")
            for wall in walls:
                f.write(f"  Wall {wall['wall_id']:03d}: {wall['orientation']}, ")
                f.write(f"L={wall['length']:.2f}m, H={wall['height']:.2f}m, ")
                f.write(f"T={wall['thickness']:.2f}m\n")
        
        logger.info(f"Saved summary: {summary_path}")
    
    # ========================================================================
    # FINALIZATION (with AI Optimization)
    # ========================================================================
    
    def _finalize_reconstruction(self) -> None:
        """
        Finalize reconstruction with Sonata AI semantic segmentation.
        
        Pipeline:
        1. Generate final IFC from detected walls
        2. Run Sonata AI on final merged global point cloud
        3. Save semantic classification results
        """
        logger.info("\n" + "=" * 60)
        logger.info("FINALIZING RECONSTRUCTION")
        logger.info("=" * 60)
        
        if len(self.latest_walls) == 0:
            logger.warning("No walls detected, nothing to finalize")
            return
        
        # === GENERATE FINAL WALL OUTPUTS ===
        logger.info("\nGenerating final wall outputs...")
        
        final_walls = self.latest_walls
        
        # Final metadata
        final_metadata = ReconstructionMetadata(
            iteration=9999,  # Special iteration for final
            timestamp=datetime.now().isoformat(),
            input_file="FINAL_RECONSTRUCTION",
            total_points_loaded=len(self.global_raw.points) if self.global_raw else 0,
            total_points_after_downsample=len(self.global_raw.points) if self.global_raw else 0,
            total_points_after_preprocessing=len(self.global_vert.points) if self.global_vert else 0,
            walls_detected=len(self.latest_walls),
            walls_after_refinement=len(final_walls)
        )
        
        # Export final outputs
        self.output_manager.export_wall_metadata_json(final_walls, 9999, final_metadata)
        self.output_manager.export_wall_segments_pickle(final_walls, 9999, final_metadata)
        
        # Final IFC
        final_ifc_path = self.output_manager.ifc_dir / "model_FINAL.ifc"
        self.ifc_generator.generate_ifc(
            final_walls,
            final_ifc_path,
            project_name="HybridBIM Final Reconstruction"
        )
        
        # Summary
        self.output_manager.save_reconstruction_summary(self.iteration, final_walls)
        
        # === RANSAC VISUALIZATION (Before Sonata) ===
        logger.info("\n" + "=" * 60)
        logger.info("GENERATING RANSAC VISUALIZATIONS")
        logger.info("=" * 60)
        
        try:
            self._generate_ransac_visualizations()
            logger.info("RANSAC visualizations completed successfully")
        except Exception as e:
            logger.error(f"RANSAC visualization failed: {e}")
            logger.warning("Continuing without RANSAC visualizations")
        
        # === SONATA AI SEMANTIC SEGMENTATION (Final Step) ===
        if self.sonata_processor is not None and self.global_raw is not None:
            logger.info("\n" + "=" * 60)
            logger.info("RUNNING SONATA AI SEMANTIC SEGMENTATION")
            logger.info("=" * 60)
            
            try:
                sonata_output_dir = self.config.output_directory / "sonata_classification"
                classified_pcd = self.sonata_processor.process_point_cloud(
                    self.global_raw,
                    sonata_output_dir
                )
                logger.info(f"Sonata classification saved to: {sonata_output_dir}")
            except Exception as e:
                logger.error(f"Sonata post-processing failed: {e}")
                logger.warning("Continuing without semantic classification")
        elif self.sonata_processor is None:
            logger.info("\nSonata AI post-processing disabled or unavailable")
        
        # Visualization (if enabled)
        if self.config.output.enable_visualization and self.global_vert:
            logger.info("\nLaunching final visualization...")
            self.output_manager.visualize_walls_with_bboxes(
                self.global_vert,
                final_walls,
                show_points=True,
                show_bboxes=True
            )
        
        logger.info("\n" + "=" * 60)
        logger.info("RECONSTRUCTION COMPLETE")
        logger.info(f"Total iterations: {self.iteration}")
        logger.info(f"Final walls: {len(final_walls)}")
        logger.info(f"Output directory: {self.config.output_directory}")
        logger.info("=" * 60)


# ============================================================================
# COMMAND-LINE INTERFACE
# ============================================================================

def setup_logging(log_level: str, log_dir: Optional[Path] = None) -> None:
    """
    Setup logging configuration.
    
    Args:
        log_level: Log level (DEBUG, INFO, WARNING, ERROR)
        log_dir: Optional directory for log file
    """
    # Configure root logger
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    handlers = [logging.StreamHandler(sys.stdout)]
    
    # Add file handler if log_dir provided
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / f"reconstruction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=handlers
    )


def natural_sort_key(filename: str):
    """
    Generate sort key for natural/numeric sorting.
    
    Handles filenames like: clip_001.ply, clip_002.ply, etc.
    Also works with: scan1.ply, scan2.ply, scan10.ply (sorts correctly)
    
    Args:
        filename: Filename to generate key for
        
    Returns:
        Sort key tuple
    """
    import re
    
    # Split filename into text and number parts
    parts = re.split(r'(\d+)', filename)
    
    # Convert numeric parts to integers for proper sorting
    key_parts = []
    for part in parts:
        if part.isdigit():
            key_parts.append(int(part))
        else:
            key_parts.append(part.lower())
    
    return tuple(key_parts)


def main():
    """Main entry point with command-line interface."""
    
    parser = argparse.ArgumentParser(
        description="HybridBIM - Real-time Wall Reconstruction System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # File watcher mode (continuous monitoring)
  python hybrid_bim_reconstructor.py --watch_dir ./scans --output_dir ./output
  
  # Batch mode - process directory (auto-sorted)
  python hybrid_bim_reconstructor.py --batch_dir ./scans --output_dir ./output
  
  # Batch mode - specific files
  python hybrid_bim_reconstructor.py --batch_files scan1.ply scan2.ply --output_dir ./output
  
  # Enable AI parametric optimization on final save
  python hybrid_bim_reconstructor.py --batch_dir ./scans --output_dir ./output --optimize
  
  # Debug mode with visualization
  python hybrid_bim_reconstructor.py --batch_dir ./scans --output_dir ./output --debug --visualize
        """
    )
    
    # === Input/Output ===
    parser.add_argument(
        '--watch_dir',
        type=Path,
        help='Directory to watch for new PLY files (file watcher mode)'
    )
    parser.add_argument(
        '--batch_dir',
        type=Path,
        help='Directory containing PLY files to process (batch mode - auto-sorted)'
    )
    parser.add_argument(
        '--batch_files',
        type=str,
        nargs='+',
        help='Specific PLY files to process (batch mode)'
    )
    parser.add_argument(
        '--output_dir',
        type=Path,
        required=True,
        help='Output directory for all results'
    )
    
    # === Processing Options ===
    parser.add_argument(
        '--optimize',
        action='store_true',
        help='Enable AI parametric optimization on final save'
    )
    parser.add_argument(
        '--update_frequency',
        type=int,
        default=3,
        help='Update IFC every N frames (default: 3)'
    )
    
    # === Visualization & Debugging ===
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Enable final visualization (requires display)'
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug mode (verbose logging, intermediate exports)'
    )
    parser.add_argument(
        '--no-sonata',
        action='store_true',
        help='Disable Sonata AI post-processing'
    )
    
    # === Logging ===
    parser.add_argument(
        '--log_level',
        type=str,
        default='INFO',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help='Logging level'
    )
    
    args = parser.parse_args()
    
    # === Validate Arguments ===
    mode_count = sum([
        args.watch_dir is not None,
        args.batch_dir is not None,
        args.batch_files is not None
    ])
    
    if mode_count == 0:
        parser.error("Must specify one of: --watch_dir, --batch_dir, or --batch_files")
    
    if mode_count > 1:
        parser.error("Can only use one mode: --watch_dir, --batch_dir, or --batch_files")
    
    # === Setup Logging ===
    log_level = 'DEBUG' if args.debug else args.log_level
    setup_logging(log_level, args.output_dir / "logs")
    
    # === Print Banner ===
    logger.info("")
    logger.info("=" * 60)
    logger.info("  HybridBIM - Real-time Wall Reconstruction System")
    logger.info("=" * 60)
    logger.info("")
    
    # === Create Configuration ===
    config = HybridBIMConfig()
    
    # Update from command-line arguments
    config.output_directory = args.output_dir
    config.enable_final_optimization = args.optimize
    config.output.update_every_n_frames = args.update_frequency
    config.output.enable_visualization = args.visualize
    
    # Disable Sonata if requested
    if args.no_sonata:
        config.output.enable_sonata_postprocessing = False
    
    if args.debug:
        config.output.export_debug_preprocessed_ply = True
        config.output.log_level = 'DEBUG'
    
    # === Run Reconstruction ===
    reconstructor = HybridBIMReconstructor(config)
    
    try:
        if args.watch_dir:
            # === FILE WATCHER MODE ===
            config.watch_directory = args.watch_dir
            config.batch_mode = False
            
            if not args.watch_dir.exists():
                logger.error(f"Watch directory does not exist: {args.watch_dir}")
                sys.exit(1)
            
            reconstructor.run_file_watcher()
            
        elif args.batch_dir:
            # === BATCH DIR MODE ===
            config.batch_mode = True
            batch_dir = Path(args.batch_dir)
            
            if not batch_dir.exists():
                logger.error(f"Batch directory does not exist: {batch_dir}")
                sys.exit(1)
            
            if not batch_dir.is_dir():
                logger.error(f"Path is not a directory: {batch_dir}")
                sys.exit(1)
            
            # Find all PLY files (case-insensitive)
            input_files = list(batch_dir.glob("*.ply")) + list(batch_dir.glob("*.PLY"))
            
            if len(input_files) == 0:
                logger.error(f"No PLY files found in directory: {batch_dir}")
                sys.exit(1)
            
            # Sort files naturally
            input_files = sorted(input_files, key=lambda p: natural_sort_key(p.name))
            
            logger.info(f"Found {len(input_files)} PLY files in {batch_dir}")
            for i, f in enumerate(input_files, 1):
                logger.info(f"  {i}. {f.name}")
            
            # Run batch processing
            reconstructor.run_batch_mode(input_files)
            
        elif args.batch_files:
            # === BATCH FILES MODE ===
            config.batch_mode = True
            input_files = []
            
            for file_path in args.batch_files:
                path = Path(file_path)
                
                if not path.exists():
                    logger.warning(f"File not found, skipping: {file_path}")
                    continue
                
                if path.suffix.lower() != '.ply':
                    logger.warning(f"Not a PLY file, skipping: {file_path}")
                    continue
                
                input_files.append(path)
            
            if len(input_files) == 0:
                logger.error("No valid PLY files found")
                sys.exit(1)
            
            logger.info(f"Processing {len(input_files)} PLY files")
            
            # Run batch processing
            reconstructor.run_batch_mode(input_files)
    
    except KeyboardInterrupt:
        logger.info("\n\nInterrupted by user")
        sys.exit(0)
    
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    print("DEBUG: Script started")
    print(f"DEBUG: sys.argv = {sys.argv}")
    try:
        main()
        print("DEBUG: main() completed")
    except SystemExit as e:
        print(f"DEBUG: SystemExit caught with code {e.code}")
        raise
    except Exception as e:
        print(f"DEBUG: Exception caught: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        raise
