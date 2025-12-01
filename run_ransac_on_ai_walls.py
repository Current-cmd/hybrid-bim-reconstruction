#!/usr/bin/env python3
"""
Run RANSAC wall detection on AI-segmented wall point clouds.
Generates bounding box visualizations without IFC export.
"""

import sys
import subprocess
from pathlib import Path

def run_ransac_on_ai_walls(ply_path, output_dir):
    """
    Run RANSAC detection using the hybrid_bim_reconstructor in single-file mode.
    
    Args:
        ply_path: Path to AI wall PLY file
        output_dir: Output directory for results
    """
    print(f"\n{'='*80}")
    print(f"Running RANSAC on: {ply_path.name}")
    print(f"Output: {output_dir}")
    print(f"{'='*80}\n")
    
    # Create a temporary directory with just this file
    temp_dir = Path(__file__).parent / f"temp_{ply_path.stem}"
    temp_dir.mkdir(exist_ok=True)
    
    # Copy the PLY file to temp directory
    import shutil
    temp_ply = temp_dir / "scan_001.ply"
    shutil.copy(ply_path, temp_ply)
    
    # Run hybrid_bim_reconstructor
    cmd = [
        "conda", "run", "-n", "open3d_project_env",
        "python", "hybrid_bim_reconstructor.py",
        "--batch_dir", str(temp_dir),
        "--output_dir", str(output_dir),
        "--update_frequency", "1"
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    # Cleanup temp directory
    shutil.rmtree(temp_dir)
    
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)
    
    return result.returncode == 0

def main():
    base_dir = Path(__file__).parent
    
    datasets = [
        {
            'ply': base_dir / 'walls_2nd_floor_ai.ply',
            'output': base_dir / 'output_ai_2nd_floor_ransac'
        },
        {
            'ply': base_dir / 'walls_4th_floor_ai.ply',
            'output': base_dir / 'output_ai_4th_floor_ransac'
        }
    ]
    
    print("\n" + "="*80)
    print("RANSAC WALL DETECTION ON AI-SEGMENTED WALLS")
    print("="*80)
    print("Processing AI wall point clouds with RANSAC plane detection\n")
    
    for dataset in datasets:
        if dataset['ply'].exists():
            success = run_ransac_on_ai_walls(dataset['ply'], dataset['output'])
            if success:
                print(f"✓ Successfully processed {dataset['ply'].name}")
            else:
                print(f"✗ Failed to process {dataset['ply'].name}")
        else:
            print(f"⚠️  File not found: {dataset['ply']}")
    
    print("\n" + "="*80)
    print("RANSAC DETECTION COMPLETE")
    print("="*80)
    print("\nNow run visualize_ransac_outputs.py to generate bounding box visualizations")

if __name__ == "__main__":
    main()
