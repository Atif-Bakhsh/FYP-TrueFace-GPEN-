# TrueFace - GPEN Nose Inpainting

A face inpainting project using GPEN (GAN Prior Embedded Network) specifically configured for nose reconstruction and facial enhancement.

## Table of Contents
- [Overview](#overview)
- [Requirements](#requirements)
- [Installation](#installation)
- [Model Weights Setup](#model-weights-setup)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Credits](#credits)

## Overview

This project uses GPEN for nose inpainting - detecting and reconstructing nose regions in face images. The system:
1. Detects faces using RetinaFace
2. Parses facial features to identify the nose region
3. Masks out the nose area
4. Uses GPEN to inpaint/reconstruct the nose region

## Requirements

- Python 3.8+
- CUDA-capable GPU (recommended) or CPU
- 8GB+ RAM
- Windows/Linux/macOS

### Python Dependencies

Dependencies are declared in the root `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/Atif-Bakhsh/FYP-TrueFace-GPEN-.git
cd FYP-TrueFace-GPEN-
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

Or manually install:

```bash
pip install "torch>=1.8.0" torchvision opencv-python numpy scikit-image scipy pillow tqdm matplotlib ninja
```

### Step 3: Download Model Weights

**IMPORTANT:** Model weights are NOT included in the repository due to size constraints (>100MB each).

Download the following model files and place them in `GPEN/weights/`:

| Model File | Size | Purpose | Download Link |
|------------|------|---------|---------------|
| `GPEN-Inpainting-1024.pth` | 272 MB | Nose inpainting | [Google Drive](https://drive.google.com/file/d/1eDS4AUxR_jCRXL54ViOvr1VH_E-FdlvK/view?usp=sharing) |
| `GPEN-BFR-512.pth` | 271 MB | Face enhancement | [Google Drive](https://drive.google.com/file/d/1g3BREbODY3OHgNr7eWZXOaPMr40LSeQu/view?usp=sharing) |
| `ParseNet-latest.pth` | 82 MB | Face parsing (nose detection) | [Google Drive](https://drive.google.com/file/d/1b0T6Xk9y_L4qOGPVQBLmkR6F9vLaLFaF/view?usp=sharing) |
| `RetinaFace-R50.pth` | 105 MB | Face detection | [Google Drive](https://drive.google.com/file/d/1LRdKZqj4pBPL7XvhVDd1T6_1jd1cFO9v/view?usp=sharing) |

**Alternative:** You can download from the original GPEN repository:
```bash
# Visit: https://github.com/yangxy/GPEN
# Follow their instructions to download weights
```

**Directory structure after setup:**
```
TrueFace/
├── GPEN/
│   ├── weights/
│   │   ├── GPEN-Inpainting-1024.pth
│   │   ├── GPEN-BFR-512.pth
│   │   ├── ParseNet-latest.pth
│   │   └── RetinaFace-R50.pth
│   └── ...
└── ...
```

## Usage

### Quick Start: Simple Nose Inpainting

The easiest way to test nose inpainting:

```bash
python simple_nose_inpaint.py
```

This will:
- Process the default test image (`GPEN/examples/ffhq-10/00013.png`)
- Detect and mask the nose region
- Inpaint the nose using GPEN
- Save results to `GPEN/examples/nose-inpainting-results/`

**To use your own image:**
1. Edit `simple_nose_inpaint.py`
2. Change line 23: `IMAGE_PATH = 'examples/ffhq-10/YOUR_IMAGE.png'`
3. Run the script

### Advanced: Custom Nose Inpainting

For more control, use the `nose_inpainting.py` script:

```bash
cd GPEN
python ../nose_inpainting.py --input path/to/image.jpg --output path/to/output.png
```

**Options:**
- `--input`: Input image path (required)
- `--output`: Output path (optional, auto-generated if not specified)
- `--model`: Model name (default: `GPEN-Inpainting-1024`)
- `--size`: Model input size (default: 1024)
- `--device`: Device to use (`cuda` or `cpu`, default: `cuda`)
- `--aligned`: Use this flag if your input is already an aligned face
- `--no-viz`: Disable visualization/comparison output

**Example:**
```bash
python nose_inpainting.py --input examples/ffhq-10/00010.png --size 1024 --device cuda
```

### Batch Processing

To process multiple images at once:

```bash
cd GPEN
python demo.py --task FaceInpainting --model GPEN-Inpainting-1024 --in_size 1024 --use_cuda --indir examples/ffhq-10 --outdir examples/nose-inpainting-results
```

**Note:** The demo.py uses random brush stroke masks, not nose-specific detection. For precise nose inpainting, use the scripts above.

## Project Structure

```
TrueFace/
├── GPEN/                           # Main GPEN framework
│   ├── weights/                    # Model weights (download separately)
│   ├── examples/                   # Example images
│   │   ├── ffhq-10/               # Test face images
│   │   └── nose-inpainting-results/ # Output directory (auto-created)
│   ├── face_detect/               # Face detection module
│   ├── face_parse/                # Face parsing (nose detection)
│   ├── face_model/                # GPEN models
│   ├── demo.py                    # General purpose demo
│   └── ...
├── simple_nose_inpaint.py         # Simple nose inpainting script (RECOMMENDED)
├── nose_inpainting.py             # Advanced nose inpainting with CLI
├── nose_inpainting_notebook.ipynb # Jupyter notebook version
├── requirements.txt               # Root Python dependencies
├── CONTRIBUTING.md                # Contribution and verification guide
├── ROADMAP.md                     # Planned project improvements
├── CHANGELOG.md                   # Release history
├── .gitignore                     # Git ignore configuration
└── README.md                      # This file
```

## Output Files

When you run nose inpainting, the following files are generated in the output directory:

1. `01_original.png` - Original input image
2. `02_nose_mask.png` - Detected nose mask
3. `03_masked_image.png` - Image with nose masked out (white)
4. `04_inpainted_result.png` - Final inpainted result
5. `comparison_all.png` - Side-by-side comparison of all steps
6. `comparison_original_vs_inpainted.png` - Before/after comparison

## Troubleshooting

### Common Issues

#### 1. "No module named 'face_parse'"

**Solution:** Make sure you're running from the correct directory:
```bash
# For simple_nose_inpaint.py
python simple_nose_inpaint.py  # Run from TrueFace root

# For nose_inpainting.py
cd GPEN
python ../nose_inpainting.py --input examples/ffhq-10/00010.png
```

#### 2. "Could not load model weights"

**Solution:**
- Verify weights are downloaded to `GPEN/weights/`
- Check file names match exactly (case-sensitive)
- Ensure files are not corrupted (redownload if needed)

#### 3. "CUDA out of memory"

**Solution:**
- Use CPU instead: add `--device cpu` to your command
- Reduce model size: use `--size 512` instead of 1024
- Close other GPU-intensive applications

#### 4. "No face detected"

**Solution:**
- Ensure image contains a clear, frontal face
- Image should be well-lit
- Face should be at least 100x100 pixels
- Try with a different test image

#### 5. "FileNotFoundError: image path"

**Solution:**
- Use absolute paths or ensure you're in the correct directory
- For `simple_nose_inpaint.py`, paths are relative to GPEN folder
- Check that the image file exists

### Performance Tips

1. **GPU Usage:** Always use `--use_cuda` or `--device cuda` for faster processing
2. **Batch Processing:** Process multiple images at once for efficiency
3. **Image Size:** Larger images (1024x1024) give better quality but are slower
4. **CPU Fallback:** If no GPU, the code automatically falls back to CPU

## Hardware Requirements

### Minimum:
- CPU: Any modern processor
- RAM: 4GB
- GPU: None (CPU mode)
- Disk: 2GB free space

### Recommended:
- CPU: Intel i5 or AMD Ryzen 5
- RAM: 8GB+
- GPU: NVIDIA GPU with 4GB+ VRAM (GTX 1060 or better)
- Disk: 5GB free space

## Credits

This project is based on:
- **GPEN (GAN Prior Embedded Network):** [yangxy/GPEN](https://github.com/yangxy/GPEN)
- **Paper:** "GAN Prior Embedded Network for Blind Face Restoration in the Wild" (CVPR 2021)

### Original Authors:
- Tao Yang (yangxy@gmail.com)

### Project Contributors:
- Atif Bakhsh (FYP - TrueFace)

## License

Please refer to the original GPEN repository for licensing information.

## Support

For issues related to:
- **This project:** Open an issue on GitHub
- **Original GPEN:** Visit [yangxy/GPEN](https://github.com/yangxy/GPEN)

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup,
testing, and pull request guidance, and [ROADMAP.md](ROADMAP.md) for planned
work.

## Citation

If you use this work, please cite the original GPEN paper:

```bibtex
@inproceedings{yang2021gan,
  title={GAN Prior Embedded Network for Blind Face Restoration in the Wild},
  author={Yang, Tao and Ren, Peiran and Xie, Xuansong and Zhang, Lei},
  booktitle={IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2021}
}
```

---

**Last Updated:** July 2026
**Version:** 0.1.0
