# RASplat

## Installation

Use Python 3.10, PyTorch 2.0.1, and CUDA 11.8.

```bash
conda create -n rasplat python=3.10 -y
conda activate rasplat

python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt "numpy<2" "opencv-python<4.12"
```

Install `diff_gaussian_rasterization` from a compatible source checkout with
CUDA Toolkit 11.8 and a C++ compiler available:

```bash
python -m pip install --no-build-isolation /path/to/diff-gaussian-rasterization
```

The extension must support `GaussianRasterizationSettings(antialiasing=...)`
and return three values from the rasterizer.
