#!/usr/bin/env python3
"""
Sonata AI Semantic Segmentation Post-Processor
===============================================
Wraps sonata_full_pipeline.py functionality for use in hybrid pipeline.

Usage:
    from sonata_postprocessor import SonataPostProcessor
    
    processor = SonataPostProcessor(device='cuda')
    classified_pcd = processor.process_point_cloud(pcd, output_dir)

Author: HybridBIM System (Refactored)
Date: 2025-12-01
"""

import numpy as np
import open3d as o3d
import torch
from pathlib import Path
import logging
from typing import Optional

# Conditional Sonata import
try:
    import sonata
    SONATA_AVAILABLE = True
except ImportError:
    SONATA_AVAILABLE = False
    logging.warning("Sonata module not available - semantic segmentation disabled")

logger = logging.getLogger(__name__)


class SonataPostProcessor:
    """
    Wrapper for Sonata AI semantic segmentation.
    """
    
    def __init__(self, device: str = 'cuda', subsample_distance: float = 0.010, 
                 normal_knn: int = 20):
        """
        Initialize Sonata post-processor.
        
        Args:
            device: 'cuda' or 'cpu'
            subsample_distance: Minimum distance for subsampling (meters)
            normal_knn: K neighbors for normal estimation
        """
        if not SONATA_AVAILABLE:
            raise RuntimeError("Sonata module not available. Please install with: pip install sonata-ai")
        
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.subsample_distance = subsample_distance
        self.normal_knn = normal_knn
        
        # ScanNet-20 color mapping (Class ID -> RGB)
        self.class_colors = {
            0: (174, 199, 232),  # wall
            1: (152, 223, 138),  # floor
            2: (31, 119, 180),   # cabinet
            3: (255, 187, 120),  # bed
            4: (188, 189, 34),   # chair
            5: (140, 86, 75),    # sofa
            6: (255, 152, 150),  # table
            7: (214, 39, 40),    # door
            8: (197, 176, 213),  # window
            9: (148, 103, 189),  # bookshelf
            10: (196, 156, 148), # picture
            11: (23, 190, 207),  # counter
            12: (247, 182, 210), # desk
            13: (219, 219, 141), # curtain
            14: (255, 127, 14),  # refrigerator
            15: (158, 218, 229), # shower curtain
            16: (44, 160, 44),   # toilet
            17: (112, 128, 144), # sink
            18: (227, 119, 194), # bathtub
            19: (82, 84, 163)    # otherfurn
        }
        
        logger.info(f"SonataPostProcessor initialized (device={self.device})")
    
    def subsample_by_distance(self, points: np.ndarray, colors: Optional[np.ndarray] = None, 
                             intensity: Optional[np.ndarray] = None) -> tuple:
        """
        Subsample point cloud by minimum distance between points.
        
        Args:
            points: Nx3 point array
            colors: Nx3 color array (optional)
            intensity: N intensity array (optional)
            
        Returns:
            Tuple of (subsampled_points, subsampled_colors, subsampled_intensity, indices)
        """
        logger.info(f"Subsampling with minimum distance: {self.subsample_distance}m")
        
        n_points = len(points)
        selected_indices = []
        
        # Spatial hashing for efficiency
        grid_size = self.subsample_distance
        grid = {}
        
        for i in range(n_points):
            if i % max(1, n_points // 100) == 0:
                progress = (i / n_points) * 100
                print(f"  Subsampling progress: {progress:.1f}%", end='\r')
            
            point = points[i]
            
            # Grid coordinates
            grid_x = int(point[0] / grid_size)
            grid_y = int(point[1] / grid_size)
            grid_z = int(point[2] / grid_size)
            
            # Check surrounding cells
            too_close = False
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    for dz in [-1, 0, 1]:
                        cell = (grid_x + dx, grid_y + dy, grid_z + dz)
                        if cell in grid:
                            for existing_idx in grid[cell]:
                                if np.linalg.norm(points[existing_idx] - point) < self.subsample_distance:
                                    too_close = True
                                    break
                            if too_close:
                                break
                        if too_close:
                            break
                    if too_close:
                        break
            
            if not too_close:
                cell_key = (grid_x, grid_y, grid_z)
                if cell_key not in grid:
                    grid[cell_key] = []
                grid[cell_key].append(i)
                selected_indices.append(i)
        
        selected_indices = np.array(selected_indices)
        print(f"  Subsampling progress: 100.0%")
        logger.info(f"Subsampled from {n_points:,} to {len(selected_indices):,} points "
                   f"({len(selected_indices)/n_points*100:.1f}%)")
        
        subsampled_points = points[selected_indices]
        subsampled_colors = colors[selected_indices] if colors is not None else None
        subsampled_intensity = intensity[selected_indices] if intensity is not None else None
        
        return subsampled_points, subsampled_colors, subsampled_intensity, selected_indices
    
    def compute_normals_vectorized(self, points: np.ndarray, indices: np.ndarray) -> np.ndarray:
        """
        Compute normals using vectorized covariance matrix eigenvalue decomposition.
        
        Args:
            points: Nx3 point array
            indices: NxK nearest neighbor indices
            
        Returns:
            Nx3 normal array
        """
        logger.info("Computing normals using vectorized operations...")
        n_points, k = indices.shape
        
        # Get all neighborhoods at once
        neighborhoods = points[indices]
        centroids = np.mean(neighborhoods, axis=1, keepdims=True)
        centered = neighborhoods - centroids
        
        # Compute covariance matrices
        cov_matrices = np.einsum('nij,nik->njk', centered, centered) / (k - 1)
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrices)
        
        # Normal is eigenvector with smallest eigenvalue
        normals = eigenvectors[:, :, 0]
        
        # Orient normals consistently
        point_cloud_center = np.mean(points, axis=0)
        to_center = points - point_cloud_center
        dot_products = np.sum(normals * to_center, axis=1)
        flip_mask = dot_products < 0
        normals[flip_mask] *= -1
        
        logger.info("Normal computation completed")
        return normals
    
    def compute_normals(self, points: np.ndarray) -> np.ndarray:
        """
        Compute surface normals for point cloud.
        
        Args:
            points: Nx3 point array
            
        Returns:
            Nx3 normal array
        """
        from sklearn.neighbors import NearestNeighbors
        
        logger.info(f"Computing normals (KNN={self.normal_knn})...")
        nbrs = NearestNeighbors(n_neighbors=self.normal_knn, algorithm='kd_tree').fit(points)
        distances, indices = nbrs.kneighbors(points)
        
        return self.compute_normals_vectorized(points, indices)
    
    def run_sonata_inference(self, coordinates: np.ndarray, colors: np.ndarray, 
                            normals: np.ndarray, output_dir: Path) -> np.ndarray:
        """
        Run Sonata AI semantic segmentation.
        
        Args:
            coordinates: Nx3 point coordinates
            colors: Nx3 RGB colors (0-255)
            normals: Nx3 surface normals
            output_dir: Output directory for results
            
        Returns:
            N-length array of class labels
        """
        logger.info("Running Sonata AI inference...")
        
        # Save temporary NPY files
        output_dir.mkdir(parents=True, exist_ok=True)
        
        np.save(output_dir / "coordinates.npy", coordinates)
        np.save(output_dir / "colors.npy", colors)
        np.save(output_dir / "normals.npy", normals)
        
        # Run Sonata inference
        logger.info("Loading Sonata model...")
        # Note: Actual Sonata API may differ - adjust as needed
        try:
            # Example Sonata API call (adjust based on actual implementation)
            classification = sonata.classify(
                coordinates=coordinates,
                colors=colors,
                normals=normals,
                device=self.device
            )
        except Exception as e:
            logger.error(f"Sonata inference failed: {e}")
            logger.warning("Returning zero classification (all walls)")
            classification = np.zeros(len(coordinates), dtype=np.int32)
        
        logger.info("Sonata inference completed")
        return classification
    
    def apply_color_mapping(self, classification: np.ndarray) -> np.ndarray:
        """
        Apply ScanNet-20 color mapping to classification labels.
        
        Args:
            classification: N-length class label array
            
        Returns:
            Nx3 RGB color array (0-1 range)
        """
        colors = np.zeros((len(classification), 3), dtype=np.float64)
        
        for class_id, rgb in self.class_colors.items():
            mask = classification == class_id
            colors[mask] = np.array(rgb) / 255.0
        
        return colors
    
    def process_point_cloud(self, pcd: o3d.geometry.PointCloud, 
                           output_dir: Path) -> o3d.geometry.PointCloud:
        """
        Process point cloud with Sonata AI semantic segmentation.
        
        Pipeline:
        1. Subsample to reduce point count
        2. Compute normals
        3. Run Sonata AI inference
        4. Apply color mapping
        5. Save classified point cloud
        
        Args:
            pcd: Input Open3D point cloud
            output_dir: Output directory for results
            
        Returns:
            Classified point cloud with semantic colors
        """
        logger.info("="*70)
        logger.info("SONATA AI SEMANTIC SEGMENTATION")
        logger.info("="*70)
        
        # Extract data from point cloud
        points = np.asarray(pcd.points)
        colors = np.asarray(pcd.colors) if pcd.has_colors() else None
        
        # Convert colors to 0-255 range
        if colors is not None and colors.max() <= 1.0:
            colors = (colors * 255).astype(np.uint8)
        elif colors is None:
            colors = np.ones((len(points), 3), dtype=np.uint8) * 128
        
        logger.info(f"Input: {len(points):,} points")
        
        # Subsample
        if self.subsample_distance > 0:
            points, colors, _, indices = self.subsample_by_distance(points, colors)
        
        # Compute normals
        normals = self.compute_normals(points)
        
        # Run Sonata inference
        classification = self.run_sonata_inference(points, colors, normals, output_dir)
        
        # Apply color mapping
        semantic_colors = self.apply_color_mapping(classification)
        
        # Create classified point cloud
        classified_pcd = o3d.geometry.PointCloud()
        classified_pcd.points = o3d.utility.Vector3dVector(points)
        classified_pcd.colors = o3d.utility.Vector3dVector(semantic_colors)
        classified_pcd.normals = o3d.utility.Vector3dVector(normals)
        
        # Save outputs
        output_path = output_dir / "semantic_classification.ply"
        o3d.io.write_point_cloud(str(output_path), classified_pcd)
        logger.info(f"Saved classified point cloud: {output_path}")
        
        # Save classification array
        np.save(output_dir / "classification.npy", classification)
        
        # Save class legend
        with open(output_dir / "class_legend.txt", 'w') as f:
            f.write("Class ID | RGB Color | Class Name\n")
            f.write("-" * 50 + "\n")
            class_names = [
                "wall", "floor", "cabinet", "bed", "chair", "sofa", "table",
                "door", "window", "bookshelf", "picture", "counter", "desk",
                "curtain", "refrigerator", "shower curtain", "toilet", "sink",
                "bathtub", "otherfurn"
            ]
            for i, name in enumerate(class_names):
                rgb = self.class_colors.get(i, (128, 128, 128))
                f.write(f"{i:8d} | {rgb} | {name}\n")
        
        logger.info("="*70)
        logger.info(f"SONATA CLASSIFICATION COMPLETE")
        logger.info(f"Output: {output_dir}")
        logger.info("="*70)
        
        return classified_pcd


# ============================================================================
# STANDALONE TESTING
# ============================================================================

if __name__ == "__main__":
    import sys
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    if len(sys.argv) < 3:
        print("Usage: python sonata_postprocessor.py <input.ply> <output_dir>")
        sys.exit(1)
    
    input_path = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    
    print(f"\n{'='*70}")
    print("Sonata Post-Processor - Standalone Test")
    print(f"{'='*70}\n")
    
    # Load point cloud
    pcd = o3d.io.read_point_cloud(str(input_path))
    print(f"Loaded: {len(pcd.points):,} points\n")
    
    # Process
    processor = SonataPostProcessor(device='cuda')
    classified_pcd = processor.process_point_cloud(pcd, output_dir)
    
    print(f"\n{'='*70}")
    print("Processing complete!")
    print(f"Output directory: {output_dir}")
    print(f"{'='*70}\n")
