# Installation Guide - HybridBIM Reconstruction System

## Linux Setup Instructions

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Git

### Quick Setup (Recommended)

```bash
# 1. Clone the repository
git clone https://github.com/Current-cmd/hybrid-bim-reconstruction.git
cd hybrid-bim-reconstruction

# 2. Create virtual environment
python3 -m venv venv

# 3. Activate virtual environment
source venv/bin/activate

# 4. Upgrade pip
pip install --upgrade pip

# 5. Install dependencies
pip install -r requirements.txt

# 6. Verify installation
python -c "import open3d; import numpy; print('Installation successful!')"
```

### Alternative: Using Conda (Recommended for better compatibility)

```bash
# 1. Clone the repository
git clone https://github.com/Current-cmd/hybrid-bim-reconstruction.git
cd hybrid-bim-reconstruction

# 2. Create conda environment
conda create -n hybrid_bim python=3.9 -y

# 3. Activate environment
conda activate hybrid_bim

# 4. Install dependencies
pip install -r requirements.txt

# 5. Verify installation
python -c "import open3d; import numpy; print('Installation successful!')"
```

## Quick Start

### Basic Usage

```bash
# Activate environment
source venv/bin/activate  # or: conda activate hybrid_bim

# Run reconstruction on sample data
python hybrid_bim_reconstructor.py \
  --batch_dir ./your_point_clouds \
  --output_dir ./output \
  --update_frequency 3 \
  --no-sonata
```

### Run Examples

```bash
# Run quickstart examples
python hybrid_examples_quickstart.py 1  # Basic usage
python hybrid_examples_quickstart.py 3  # With Sonata AI (if installed)
```

## Dependencies Details

### Core Libraries (Required)
- **numpy** (1.x): Numerical computations
- **open3d** (≥0.13): Point cloud processing
- **scikit-learn**: DBSCAN clustering, RANSAC
- **scipy**: Peak detection, optimization
- **shapely**: 2D geometry operations
- **ifcopenshell**: IFC BIM export
- **matplotlib**: Visualization

### Optional Libraries
- **torch**: For Sonata AI semantic segmentation
- **sonata-ai**: AI-based point cloud classification

## System Requirements

### Minimum
- CPU: Multi-core processor (4+ cores recommended)
- RAM: 8 GB
- Storage: 2 GB free space
- GPU: Not required (but recommended for Sonata AI)

### Recommended
- CPU: 8+ cores
- RAM: 16 GB
- Storage: 10 GB free space
- GPU: NVIDIA GPU with 4+ GB VRAM (for Sonata AI)

## Troubleshooting

### Common Issues

**1. Open3D installation fails:**
```bash
# Try installing from conda-forge
conda install -c conda-forge open3d
```

**2. ifcopenshell not found:**
```bash
# Install from conda-forge
conda install -c conda-forge ifcopenshell
# Or from PyPI
pip install ifcopenshell
```

**3. NumPy version conflicts:**
```bash
# Ensure numpy < 2.0
pip install "numpy>=1.21.0,<2.0.0"
```

**4. Display issues (headless server):**
```bash
# Set matplotlib backend for non-GUI environments
export MPLBACKEND=Agg
python your_script.py
```

### Verify Installation

```bash
# Check all dependencies
python -c "
import numpy as np
import open3d as o3d
import sklearn
import scipy
import shapely
import ifcopenshell
import matplotlib
print('NumPy:', np.__version__)
print('Open3D:', o3d.__version__)
print('All dependencies installed successfully!')
"
```

## Advanced Configuration

### GPU Acceleration (Optional, for Sonata AI)

```bash
# Install PyTorch with CUDA support
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Verify GPU availability
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

### Headless Server Setup

```bash
# Install without GUI dependencies
pip install --no-deps open3d
export DISPLAY=:99  # Use virtual display
Xvfb :99 -screen 0 1024x768x24 &  # Start virtual framebuffer
```

## Testing Installation

```bash
# Create test directory
mkdir -p test_data

# Run basic test (requires sample .ply files)
# You'll need to add your own point cloud data

python hybrid_bim_reconstructor.py --help
```

## Updating

```bash
# Pull latest changes
git pull origin main

# Update dependencies
pip install --upgrade -r requirements.txt
```

## Uninstall

```bash
# Deactivate environment
deactivate  # or: conda deactivate

# Remove environment
rm -rf venv  # or: conda env remove -n hybrid_bim

# Remove repository
cd ..
rm -rf hybrid-bim-reconstruction
```

## Support

For issues and questions:
- GitHub Issues: https://github.com/Current-cmd/hybrid-bim-reconstruction/issues
- Check README.md for usage documentation
- Review REFACTORING_SUMMARY.md for implementation details

## License

See LICENSE file in repository root.
