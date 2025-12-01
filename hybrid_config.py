#!/usr/bin/env python3
"""
HybridBIM Configuration Module
===============================
Defines all configuration dataclasses and data structures for the hybrid reconstruction system.

Architecture:
- PreprocessingConfig: Live BIM 3-phase + Incremental adaptive downsampling
- WallSegmentationConfig: Incremental histogram + AI parametric optimization
- WallRefinementConfig: 5-stage refinement (walls-only)
- OutputConfig: Incremental-style exports (PLY, pickle, JSON, IFC)

Author: HybridBIM System
Date: 2025-11-25
"""

from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any
import numpy as np
from pathlib import Path
import json


# ============================================================================
# DATA STRUCTURES (Walls-Only)
# ============================================================================

@dataclass
class WallSegment:
    """
    Represents a detected wall segment with all geometric and semantic properties.
    
    Based on:
    - region_growing_segmenter.py Wall dataclass
    - AI-based parametric model requirements
    """
    wall_id: int
    points: np.ndarray  # Nx3 array of points belonging to this wall
    point_indices: np.ndarray  # Indices in original point cloud
    normal_2d: np.ndarray  # 2D normal vector [x, y] in floor plane
    orientation: str  # "X-aligned" or "Y-aligned" (Manhattan)
    thickness: float  # Wall thickness in meters
    height: float  # Wall height in meters
    z_min: float  # Minimum Z coordinate (floor level)
    z_max: float  # Maximum Z coordinate (ceiling level)
    boundary_line_2d: np.ndarray  # 2x2 array: [[x1,y1], [x2,y2]] endpoints in floor plane
    length: float  # Wall length in meters
    num_points: int = 0  # Number of points in segment
    
    # Refinement metadata
    refinement_applied: List[str] = field(default_factory=list)
    is_merged: bool = False
    merged_from_ids: List[int] = field(default_factory=list)
    
    # Optimization metadata
    optimized: bool = False
    original_position: Optional[np.ndarray] = None
    optimization_error: float = 0.0
    
    def __post_init__(self):
        """Compute derived properties after initialization."""
        if self.num_points == 0:
            self.num_points = len(self.points)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            'wall_id': int(self.wall_id),
            'orientation': self.orientation,
            'position_2d': self.boundary_line_2d.mean(axis=0).tolist(),
            'normal_2d': self.normal_2d.tolist(),
            'length': float(self.length),
            'thickness': float(self.thickness),
            'height': float(self.height),
            'z_min': float(self.z_min),
            'z_max': float(self.z_max),
            'num_points': int(self.num_points),
            'boundary_endpoints': self.boundary_line_2d.tolist(),
            'refinement_applied': self.refinement_applied,
            'optimized': self.optimized,
            'optimization_error': float(self.optimization_error)
        }


@dataclass
class ProcessedData:
    """
    Output from preprocessing module.
    Contains filtered point cloud and metadata.
    """
    wall_points: np.ndarray  # Filtered wall points (vertical surfaces only)
    wall_indices: np.ndarray  # Original indices of wall points
    removed_horizontal_planes: List[np.ndarray]  # List of removed floor/ceiling planes
    statistics: Dict[str, Any]  # Processing statistics
    
    def __post_init__(self):
        """Validate processed data."""
        assert len(self.wall_points) == len(self.wall_indices), \
            "Mismatch between wall_points and wall_indices"


# ============================================================================
# PREPROCESSING CONFIGURATION
# ============================================================================

@dataclass
class PreprocessingConfig:
    """
    Configuration for hybrid preprocessing pipeline.
    
    Combines:
    - Live BIM 3-phase vertical filtering (keep_vertical_auto_strict.py)
    - Incremental adaptive downsampling (incremental_reconstruction_adaptive_fixed.py)
    """
    
    # === Memory Optimization (from Incremental) ===
    max_points_memory_limit: int = 10000000# Force downsample if exceeded
    point_count_threshold_dense: int = 200000  # Switch to coarser voxel if exceeded
    voxel_size_normal: float = 0.02  # 2cm for normal point clouds
    voxel_size_dense: float = 0.05  # 5cm for dense point clouds
    
    # === Horizontal Plane Removal (from Live BIM) ===
    horizontal_ransac_loops: int = 8  # Max iterations for floor/ceiling detection
    horizontal_ransac_iterations: int = 3000  # RANSAC iterations per loop
    horizontal_ransac_distance: float = 0.04  # 4cm distance threshold
    horizontal_angle_tolerance_deg: float = 8.0  # Angle tolerance for horizontal check
    horizontal_min_inliers: int = 5000  # Minimum points for valid plane
    
    # === Band-Cutting (from Live BIM) ===
    band_cut_distance: float = 0.07  # 7cm exclusion zone around horizontal planes
    
    # === Vertical Filtering (from Live BIM) ===
    vertical_angle_tolerance_deg: float = 6.0  # Tolerance for vertical surface check
    
    # === Normal Estimation (from Incremental) ===
    normal_estimation_knn: int = 30  # K-nearest neighbors for normal computation
    normal_estimation_radius: float = 0.1  # Radius for hybrid search (optional)
    
    # === Gravity Direction ===
    gravity_direction: np.ndarray = field(default_factory=lambda: np.array([0, 0, 1.0]))
    
    def get_horizontal_cos_tolerance(self) -> float:
        """Get cosine of horizontal angle tolerance."""
        return np.cos(np.deg2rad(self.horizontal_angle_tolerance_deg))
    
    def get_vertical_sin_tolerance(self) -> float:
        """Get sine of vertical angle tolerance."""
        return np.sin(np.deg2rad(self.vertical_angle_tolerance_deg))


# ============================================================================
# WALL SEGMENTATION CONFIGURATION
# ============================================================================

@dataclass
class WallSegmentationConfig:
    """
    Configuration for wall segmentation pipeline.
    
    Combines:
    - Advanced RANSAC plane detection (from ransac.py)
    - DBSCAN clustering per plane
    - Multi-stage merging (in-plane + cross-plane + global)
    """
    
    # === Advanced RANSAC Parameters (from ransac.py) ===
    ransac_dist_thresh: float = 0.03  # 3cm distance threshold for plane fitting
    ransac_n: int = 3  # Minimum points for RANSAC sample
    ransac_num_iters: int = 1200  # RANSAC iterations per plane
    min_plane_inliers: int = 1200  # Minimum points to accept a plane (adaptive)
    max_planes: int = 80  # Maximum number of planes to detect
    max_failed_in_row: int = 10  # Stop after N consecutive failed detections
    max_wall_tilt_deg: float = 10.0  # Maximum tilt from vertical for wall planes
    
    # === DBSCAN Clustering (per plane in UV coordinates) ===
    dbscan_eps: float = 0.20  # 20cm clustering radius in plane coordinates
    dbscan_min_samples: int = 15  # Minimum points for core sample
    min_cluster_points: int = 200  # Minimum cluster size to keep
    
    # === In-Plane Merging (same RANSAC plane) ===
    merge_gap_uv: float = 0.30  # 30cm max gap between clusters in UV
    
    # === Cross-Plane Merging (parallel walls) ===
    angle_merge_max_deg: float = 60.0  # Max angle difference for similar normals
    merge_parallel_dist: float = 0.40  # 40cm max distance between parallel planes
    merge_overlap_uv: float = 0.40  # 40cm min overlap in UV coordinates
    
    # === Wall Validation ===
    min_wall_height: float = 1.2  # Minimum realistic wall height
    min_wall_length: float = 0.4  # Minimum wall length
    max_wall_thickness: float = 0.45  # Maximum realistic thickness
    min_wall_thickness: float = 0.06  # Minimum thickness
    default_wall_thickness: float = 0.20  # Default if calculation fails
    thickness_percentile: float = 90  # Percentile for thickness calculation
    
    # === Manhattan Constraints ===
    manhattan_angle_tolerance_deg: float = 5.0  # Tolerance for orthogonality
    min_parallel_wall_spacing: float = 0.10  # Minimum spacing between parallel walls
    
    # === AI Parametric Optimization (legacy - kept for compatibility) ===
    enable_parametric_optimization: bool = False  # Only on final save
    optimization_method: str = "Nelder-Mead"  # Scipy optimization method
    optimization_max_iterations: int = 1000  # Max optimization iterations
    optimization_tolerance: float = 1e-4  # Convergence tolerance


# ============================================================================
# WALL REFINEMENT CONFIGURATION
# ============================================================================

@dataclass
class WallRefinementConfig:
    """
    Configuration for 5-stage wall refinement pipeline.
    
    Based on:
    - Incremental reconstruction adaptive refinement stages
    """
    
    # === Stage 1: Co-planar Merging ===
    coplanar_position_tolerance: float = 0.10  # ±10cm position tolerance (PAPER: 10cm)
    coplanar_gap_tolerance: float = 0.30  # 30cm max gap between segments (PAPER: 30cm)
    coplanar_angle_tolerance_deg: float = 5.0  # Angle tolerance (PAPER: 5°)
    
    # === Stage 2: Height Consensus ===
    enable_height_consensus: bool = True
    mad_outlier_threshold: float = 3.0  # 3×MAD for outlier detection
    min_realistic_height: float = 2.0  # Minimum realistic height
    max_realistic_height: float = 6.0  # Maximum realistic height
    consensus_min_walls: int = 3  # Minimum walls needed for consensus
    
    # === Stage 3: Floor Anchoring ===
    enable_floor_anchoring: bool = True
    floor_percentile: int = 5  # 5th percentile for floor Z detection
    floor_tolerance: float = 0.10  # Tolerance for floor level variation
    
    # === Stage 4: Spatial Impossibility Filtering ===
    enable_spatial_filtering: bool = True  # Filter unrealistic walls
    filter_unrealistic_heights: bool = True  # Remove walls with bad heights
    filter_unrealistic_thicknesses: bool = True  # Remove walls with bad thickness
    filter_short_walls: bool = True  # Remove noise fragments
    
    # === Stage 5: Adjacent Wall Merging ===
    enable_adjacent_merging: bool = True  # Merge adjacent wall segments
    adjacent_z_tolerance: float = 0.10  # ±10cm Z-alignment tolerance
    adjacent_overlap_threshold: float = 0.5  # 50% overlap required


# ============================================================================
# ICP REGISTRATION CONFIGURATION
# ============================================================================

@dataclass
class ICPConfig:
    """
    Configuration for point-to-plane ICP registration.
    Based on Live BIM approach.
    """
    max_correspondence_distance: float = 0.2  # 20cm max distance
    estimation_method: str = "PointToPlane"  # Use point-to-plane ICP
    max_iterations: int = 50  # Maximum ICP iterations
    relative_fitness: float = 1e-6  # Convergence criteria (fitness)
    relative_rmse: float = 1e-6  # Convergence criteria (RMSE)


# ============================================================================
# OUTPUT CONFIGURATION
# ============================================================================

@dataclass
class OutputConfig:
    """
    Configuration for output generation and exports.
    
    Based on:
    - Incremental reconstruction export strategy
    - Live BIM update frequency
    """
    
    # === Update Frequency (from Live BIM) ===
    update_every_n_frames: int = 3  # Trigger segmentation every 3 frames
    
    # === Point Cloud Exports ===
    export_global_raw_ply: bool = False  # Disabled - don't export raw clouds every iteration
    export_global_vert_ply: bool = True  # Export preprocessed wall points only on segmentation triggers
    export_debug_preprocessed_ply: bool = False  # Intermediate preprocessing
    export_per_wall_ply: bool = False  # Individual wall point clouds
    
    # === Metadata Exports ===
    export_pickle: bool = True  # Pickle WallSegment objects
    export_json_metadata: bool = True  # Human-readable JSON
    
    # === IFC Export ===
    export_ifc: bool = True  # Generate IFC file
    ifc_schema: str = "IFC4"  # IFC schema version
    ifc_walls_only: bool = True  # No floor/ceiling (as per requirements)
    
    # === Visualization ===
    enable_visualization: bool = False  # Open3D viewer (debugging)
    visualization_on_update: bool = False  # Show every N frames
    
    # === Logging ===
    log_level: str = "INFO"  # DEBUG, INFO, WARNING, ERROR
    log_to_file: bool = True  # Save log to file
    log_performance_metrics: bool = True  # Track processing times
    
    # === Sonata AI Post-Processing ===
    enable_sonata_postprocessing: bool = True  # Run Sonata AI on final merged cloud
    sonata_device: str = "cuda"  # 'cuda' or 'cpu'
    sonata_subsample_distance: float = 0.010  # 1cm subsampling for AI
    sonata_normal_knn: int = 20  # K for normal estimation


# ============================================================================
# MAIN SYSTEM CONFIGURATION
# ============================================================================

@dataclass
class HybridBIMConfig:
    """
    Master configuration for HybridBIM reconstruction system.
    Combines all sub-configurations.
    """
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    segmentation: WallSegmentationConfig = field(default_factory=WallSegmentationConfig)
    refinement: WallRefinementConfig = field(default_factory=WallRefinementConfig)
    icp: ICPConfig = field(default_factory=ICPConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    
    # === Directory Paths ===
    watch_directory: Path = field(default_factory=lambda: Path("."))
    output_directory: Path = field(default_factory=lambda: Path("output"))
    
    # === Processing Options ===
    batch_mode: bool = False  # Process all files at once vs file watcher
    enable_final_optimization: bool = True  # AI parametric optimization on save
    
    def save_to_yaml(self, filepath: Path):
        """Save configuration to YAML file."""
        import yaml
        config_dict = asdict(self)
        # Convert Path objects to strings
        config_dict['watch_directory'] = str(self.watch_directory)
        config_dict['output_directory'] = str(self.output_directory)
        
        with open(filepath, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)
    
    @classmethod
    def load_from_yaml(cls, filepath: Path) -> 'HybridBIMConfig':
        """Load configuration from YAML file."""
        import yaml
        with open(filepath, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        # Reconstruct nested dataclasses
        config_dict['watch_directory'] = Path(config_dict['watch_directory'])
        config_dict['output_directory'] = Path(config_dict['output_directory'])
        
        return cls(
            preprocessing=PreprocessingConfig(**config_dict.get('preprocessing', {})),
            segmentation=WallSegmentationConfig(**config_dict.get('segmentation', {})),
            refinement=WallRefinementConfig(**config_dict.get('refinement', {})),
            icp=ICPConfig(**config_dict.get('icp', {})),
            output=OutputConfig(**config_dict.get('output', {})),
            watch_directory=config_dict['watch_directory'],
            output_directory=config_dict['output_directory'],
            batch_mode=config_dict.get('batch_mode', False),
            enable_final_optimization=config_dict.get('enable_final_optimization', True)
        )


# ============================================================================
# RECONSTRUCTION METADATA
# ============================================================================

@dataclass
class ReconstructionMetadata:
    """
    Metadata for a single reconstruction iteration.
    Logged to JSON for each iteration.
    """
    iteration: int
    timestamp: str
    input_file: str
    
    # Point cloud statistics (with defaults)
    total_points_loaded: int = 0
    total_points_after_downsample: int = 0
    total_points_after_preprocessing: int = 0
    
    # ICP registration (with defaults)
    icp_applied: bool = False
    icp_fitness: float = 0.0
    icp_rmse: float = 0.0
    
    # Wall detection
    walls_detected: int = 0
    walls_after_refinement: int = 0
    
    # Processing time
    preprocessing_time_sec: float = 0.0
    segmentation_time_sec: float = 0.0
    refinement_time_sec: float = 0.0
    ifc_generation_time_sec: float = 0.0
    total_time_sec: float = 0.0

    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return asdict(self)


if __name__ == "__main__":
    # Test configuration creation
    config = HybridBIMConfig()
    print("=== HybridBIM Default Configuration ===")
    print(f"Preprocessing voxel sizes: {config.preprocessing.voxel_size_normal}m (normal), "
          f"{config.preprocessing.voxel_size_dense}m (dense)")
    print(f"Memory limit: {config.preprocessing.max_points_memory_limit} points")
    print(f"Update frequency: Every {config.output.update_every_n_frames} frames")
    print(f"IFC schema: {config.output.ifc_schema}")
    print(f"Walls-only mode: {config.output.ifc_walls_only}")
    print("\nConfiguration created successfully!")

