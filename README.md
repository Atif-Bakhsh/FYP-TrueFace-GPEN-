# TrueFace: nose reconstruction with GPEN

[![Checks](https://github.com/Atif-Bakhsh/FYP-TrueFace-GPEN-/actions/workflows/ci.yml/badge.svg)](https://github.com/Atif-Bakhsh/FYP-TrueFace-GPEN-/actions/workflows/ci.yml)

Final-year project. TrueFace finds the nose in a face photo, masks it, and rebuilds it with a pretrained inpainting model.

**What is ours and what is not.** The `GPEN/` folder is a copy of [yangxy/GPEN](https://github.com/yangxy/GPEN), and the models are the pretrained ones its authors published. No model was trained here. TrueFace adds the nose detection and masking steps, the command-line tool, the notebook, and the tests: `nose_inpainting.py`, `simple_nose_inpaint.py`, `trueface_utils.py`, `nose_inpainting_notebook.ipynb` and `tests/`.

This is a student demo. It has not been evaluated for medical use.

## Table of Contents
- [Overview](#overview)
- [Requirements](#requirements)
- [Installation](#installation)
- [Model weights](#step-3-download-model-weights)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Credits](#credits)

## Overview

The full pipeline in `nose_inpainting.py`:
1. Detects and aligns the face using RetinaFace
2. Parses facial features to identify the nose region
3. Masks out the nose area
4. Uses GPEN to reconstruct the nose region
5. Blends only the rebuilt nose back into the original photo

`simple_nose_inpaint.py` skips steps 1 and 5 and runs on an example portrait.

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

The weights are not in this repository. Download three files, about 480 MB, from the links published by the GPEN authors:

```bash
mkdir -p GPEN/weights && cd GPEN/weights
for f in GPEN-Inpainting-1024 ParseNet-latest RetinaFace-R50; do
  curl -fLO "https://public-vigen-video.oss-cn-shanghai.aliyuncs.com/robin/models/$f.pth"
done
cd ../..
```

| Model file | Size | Purpose |
|------------|------|---------|
| `GPEN-Inpainting-1024.pth` | 285 MB | Nose inpainting |
| `ParseNet-latest.pth` | 85 MB | Face parsing (nose detection) |
| `RetinaFace-R50.pth` | 109 MB | Face detection |

**Directory structure after setup:**
```
TrueFace/
├── GPEN/
│   ├── weights/
│   │   ├── GPEN-Inpainting-1024.pth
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
2. Change `IMAGE_PATH = 'examples/ffhq-10/YOUR_IMAGE.png'`
3. Run the script

### Advanced: Custom Nose Inpainting

For more control, use the `nose_inpainting.py` script:

```bash
python nose_inpainting.py --input path/to/image.jpg --output path/to/output.png
```

**Options:**
- `--input`: Input image path (required)
- `--output`: Output path (optional, auto-generated if not specified)
- `--model`: Model name (default: `GPEN-Inpainting-1024`)
- `--size`: Model input size. Keep the default of 1024 for `GPEN-Inpainting-1024`
- `--device`: `auto`, `cuda` or `cpu` (default: `auto`). Without CUDA it falls back to the CPU
- `--aligned`: Use this flag if your input is already an aligned face
- `--no-viz`: Disable visualization/comparison output

**Example:**
```bash
python nose_inpainting.py --input GPEN/examples/ffhq-10/00000.png --output result.png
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
├── simple_nose_inpaint.py         # Quick start on one example image
├── nose_inpainting.py             # Command-line tool: detect, align, mask, inpaint, blend
├── trueface_utils.py              # Shared mask, blending and device helpers
├── tests/                         # Tests that need no model weights
├── nose_inpainting_notebook.ipynb # Jupyter notebook version
├── requirements.txt               # Root Python dependencies
├── CONTRIBUTING.md                # Contribution and verification guide
├── ROADMAP.md                     # Planned project improvements
├── CHANGELOG.md                   # Release history
├── .gitignore                     # Git ignore configuration
└── README.md                      # This file
```

## Output Files

`simple_nose_inpaint.py` writes these files to `GPEN/examples/nose-inpainting-results/`:

1. `01_original.png` - Original input image
2. `02_nose_mask.png` - Detected nose mask
3. `03_masked_image.png` - Image with nose masked out (white)
4. `04_inpainted_result.png` - Final inpainted result
5. `comparison_all.png` - Side-by-side comparison of all steps
6. `comparison_original_vs_inpainted.png` - Before/after comparison

## Troubleshooting

### Common Issues

#### 1. "No module named 'face_parse'"

**Solution:** Keep the scripts in the repository root, next to the `GPEN/` folder. They can be run from any directory.

#### 2. "Missing model weights"

**Solution:**
- Verify weights are downloaded to `GPEN/weights/`
- Check file names match exactly (case-sensitive)
- Ensure files are not corrupted (redownload if needed)

#### 3. "CUDA out of memory"

**Solution:**
- Use CPU instead: add `--device cpu` to your command
- Close other GPU-intensive applications

#### 4. "No face detected"

**Solution:**
- Ensure image contains a clear, frontal face
- Image should be well-lit
- Face should be at least 100x100 pixels
- Try with a different test image

#### 5. "FileNotFoundError: image path"

**Solution:**
- For `nose_inpainting.py`, relative paths start from the folder you run it in
- For `simple_nose_inpaint.py`, `IMAGE_PATH` is relative to the GPEN folder
- Check that the image file exists

### Performance Tips

1. **GPU usage:** a CUDA GPU is used automatically when there is one. `demo.py` needs `--use_cuda`
2. **Batch Processing:** Process multiple images at once for efficiency
3. **Image Size:** Larger images (1024x1024) give better quality but are slower
4. **CPU fallback:** without CUDA the scripts use the CPU

## Tests

```bash
pip install pytest
python -m pytest tests
```

The tests cover the mask, blending, device and weight-file logic. They do not measure reconstruction quality.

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

GPEN is published for academic and non-commercial use only (© Alibaba, 2021). Because TrueFace includes GPEN, the same limit applies to this repository.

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

**Last Updated:** December 2026
