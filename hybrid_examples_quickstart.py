#!/usr/bin/env python3
"""
Quick Start Example: Using Refactored HybridBIM Pipeline
=========================================================

This example demonstrates the new workflow with:
1. Advanced RANSAC wall detection
2. Sonata AI semantic segmentation

Author: HybridBIM System
Date: 2025-12-01

Usage:
    python hybrid_examples_quickstart.py [1-6]
"""

from pathlib import Path
from hybrid_config import HybridBIMConfig
from hybrid_bim_reconstructor import HybridBIMReconstructor

# ============================================================================
# BASIC USAGE - Default Settings
# ============================================================================

def example_basic():
    """
    Basic usage with default advanced RANSAC settings.
    """
    print("Example 1: Basic Usage with Advanced RANSAC\n")
    
    # Create default configuration
    config = HybridBIMConfig()
    
    # Set directories
    config.watch_directory = Path("./scans")
    config.output_directory = Path("./output")
    
    # Optional: Adjust update frequency
    config.output.update_every_n_frames = 3  # Process every 3rd scan
    
    # Create reconstructor
    reconstructor = HybridBIMReconstructor(config)
    
    # Run batch mode
    scan_files = sorted(config.watch_directory.glob("*.ply"))
    reconstructor.run_batch_mode(scan_files)
    
    print("\nBasic reconstruction complete!")
    print(f"Output: {config.output_directory}")
    print(f"- IFC model: {config.output_directory}/ifc/model_FINAL.ifc")
    print(f"- Sonata classification: {config.output_directory}/sonata_classification/")


# ============================================================================
# ADVANCED USAGE - Custom RANSAC Parameters
# ============================================================================

def example_custom_ransac():
    """
    Custom RANSAC parameters for specific use case.
    """
    print("Example 2: Custom RANSAC for Long Corridor\n")
    
    config = HybridBIMConfig()
    config.watch_directory = Path("./long_corridor_scans")
    config.output_directory = Path("./output_corridor")
    
    # Adjust RANSAC for long corridors
    config.segmentation.max_planes = 100  # Allow more planes
    config.segmentation.min_plane_inliers = 800  # Lower threshold for sparser data
    config.segmentation.merge_parallel_dist = 0.50  # Wider parallel merge tolerance
    
    # Adjust merging for better consolidation
    config.refinement.coplanar_position_tolerance = 0.15  # Tighter merging
    config.refinement.coplanar_gap_tolerance = 0.50  # Allow larger gaps
    
    reconstructor = HybridBIMReconstructor(config)
    scan_files = sorted(config.watch_directory.glob("*.ply"))
    reconstructor.run_batch_mode(scan_files)
    
    print("\nCorridor reconstruction complete with custom parameters!")


# ============================================================================
# SONATA AI CONFIGURATION
# ============================================================================

def example_sonata_config():
    """
    Configure Sonata AI post-processing.
    """
    print("Example 3: Sonata AI Configuration\n")
    
    config = HybridBIMConfig()
    config.watch_directory = Path("./scans")
    config.output_directory = Path("./output_with_ai")
    
    # Enable Sonata AI post-processing
    config.output.enable_sonata_postprocessing = True
    config.output.sonata_device = "cuda"  # Use GPU (or "cpu")
    config.output.sonata_subsample_distance = 0.015  # 1.5cm spacing (faster)
    config.output.sonata_normal_knn = 30  # More neighbors for smoother normals
    
    reconstructor = HybridBIMReconstructor(config)
    scan_files = sorted(config.watch_directory.glob("*.ply"))
    reconstructor.run_batch_mode(scan_files)
    
    print("\nReconstruction with Sonata AI complete!")
    print(f"Semantic classification: {config.output_directory}/sonata_classification/")
    print("  - semantic_classification.ply (color-coded)")
    print("  - classification.npy (class labels)")
    print("  - class_legend.txt (class mapping)")


# ============================================================================
# DISABLE SONATA (WALLS-ONLY WORKFLOW)
# ============================================================================

def example_walls_only():
    """
    Disable Sonata AI for walls-only reconstruction.
    """
    print("Example 4: Walls-Only (No Sonata AI)\n")
    
    config = HybridBIMConfig()
    config.watch_directory = Path("./scans")
    config.output_directory = Path("./output_walls_only")
    
    # Disable Sonata AI
    config.output.enable_sonata_postprocessing = False
    
    # Faster processing (every scan)
    config.output.update_every_n_frames = 1
    
    reconstructor = HybridBIMReconstructor(config)
    scan_files = sorted(config.watch_directory.glob("*.ply"))
    reconstructor.run_batch_mode(scan_files)
    
    print("\nWalls-only reconstruction complete (no AI classification)!")


# ============================================================================
# PARAMETER TUNING FOR SPARSE DATA
# ============================================================================

def example_sparse_data():
    """
    Tuning for sparse or low-quality point clouds.
    """
    print("Example 5: Sparse Data Handling\n")
    
    config = HybridBIMConfig()
    config.watch_directory = Path("./sparse_scans")
    config.output_directory = Path("./output_sparse")
    
    # Lower detection thresholds
    config.segmentation.min_plane_inliers = 600  # Accept smaller planes
    config.segmentation.min_cluster_points = 100  # Smaller clusters OK
    config.segmentation.dbscan_eps = 0.30  # Wider clustering radius
    
    # Relaxed wall validation
    config.segmentation.min_wall_length = 0.3  # Shorter walls
    config.segmentation.min_wall_height = 1.0  # Lower walls
    
    # Aggressive merging to consolidate fragments
    config.refinement.coplanar_gap_tolerance = 1.0  # Large gap tolerance
    config.refinement.enable_adjacent_merging = True
    
    reconstructor = HybridBIMReconstructor(config)
    scan_files = sorted(config.watch_directory.glob("*.ply"))
    reconstructor.run_batch_mode(scan_files)
    
    print("\nSparse data reconstruction complete with relaxed thresholds!")


# ============================================================================
# COMPARING ADVANCED RANSAC PARAMETERS
# ============================================================================

def example_parameter_comparison():
    """
    Show how to compare different RANSAC parameter sets.
    """
    print("Example 6: Parameter Comparison\n")
    
    parameter_sets = [
        {
            'name': 'Conservative',
            'max_planes': 50,
            'min_plane_inliers': 2000,
            'merge_parallel_dist': 0.30
        },
        {
            'name': 'Balanced (Default)',
            'max_planes': 80,
            'min_plane_inliers': 1200,
            'merge_parallel_dist': 0.40
        },
        {
            'name': 'Aggressive',
            'max_planes': 120,
            'min_plane_inliers': 800,
            'merge_parallel_dist': 0.60
        }
    ]
    
    scans_dir = Path("./test_scans")
    
    for params in parameter_sets:
        print(f"\nTesting: {params['name']}")
        
        config = HybridBIMConfig()
        config.watch_directory = scans_dir
        config.output_directory = Path(f"./output_{params['name'].lower()}")
        
        # Apply parameters
        config.segmentation.max_planes = params['max_planes']
        config.segmentation.min_plane_inliers = params['min_plane_inliers']
        config.segmentation.merge_parallel_dist = params['merge_parallel_dist']
        
        reconstructor = HybridBIMReconstructor(config)
        scan_files = sorted(scans_dir.glob("*.ply"))
        reconstructor.run_batch_mode(scan_files)
        
        print(f"  Output: {config.output_directory}")
    
    print("\n\nComparison complete! Review outputs to select best parameters.")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    import sys
    
    examples = {
        '1': ('Basic Usage', example_basic),
        '2': ('Custom RANSAC for Corridors', example_custom_ransac),
        '3': ('Sonata AI Configuration', example_sonata_config),
        '4': ('Walls-Only (No AI)', example_walls_only),
        '5': ('Sparse Data Handling', example_sparse_data),
        '6': ('Parameter Comparison', example_parameter_comparison),
    }
    
    print("="*70)
    print("HybridBIM Quick Start Examples")
    print("="*70)
    print("\nAvailable examples:")
    for key, (name, _) in examples.items():
        print(f"  {key}. {name}")
    print()
    
    if len(sys.argv) > 1:
        choice = sys.argv[1]
    else:
        choice = input("Select example (1-6): ").strip()
    
    if choice in examples:
        print("\n" + "="*70)
        _, example_func = examples[choice]
        example_func()
        print("="*70 + "\n")
    else:
        print("Invalid choice. Please select 1-6.")
        sys.exit(1)
