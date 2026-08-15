# AI-Based Restoration of Degraded Images for Semiconductor Inspection

An AI/ML project that restores noisy, low-resolution semiconductor inspection images using deep learning. The model takes a 128×128 degraded (noisy, low-resolution) grayscale image and outputs a clean, sharp 256×256 restored image — removing speckle and Gaussian noise while performing 2× super-resolution.

## Overview

Semiconductor inspection systems often produce images degraded by sensor noise and resolution limitations, making defect detection harder. This project trains and compares two deep learning models to restore such images:

- **Baseline** — a U-Net architecture with bicubic upsampling and residual correction
- **Proposed model** — a lightweight NAFNet-style architecture (~7× fewer parameters than the baseline)

Both models are benchmarked against classical bicubic interpolation to demonstrate the value of a learned approach.

## Results

Evaluated on a held-out validation set of 320 image pairs:

| Method | PSNR (dB) | SSIM | Parameters | Inference Speed |
|---|---|---|---|---|
| Bicubic Interpolation (no training) | 23.28 ± 3.61 | 0.5554 ± 0.1935 | 0 | ~0 ms |
| Baseline U-Net | 28.28 ± 4.87 | 0.7574 ± 0.1620 | ~7.7M | 4.74 ms/image |
| NAFNet (proposed) | 27.77 ± 4.68 | 0.7454 ± 0.1576 | ~1.13M | 8.97 ms/image |

Both trained models significantly outperform classical interpolation. NAFNet achieves comparable quality to the baseline using roughly 7× fewer parameters, at the cost of slightly higher per-image latency due to its more complex block design.

Additional evaluation was performed on a fully unseen blind test set (400 samples, no ground truth) to visually confirm generalization.

## Project Structure

```
project/
├── data/
│   ├── train/{degraded, ground_truth}/
│   ├── validation/{degraded, ground_truth}/
│   └── test/{degraded}/
├── models/                  # trained model weights (.pth)
├── checkpoints/             # per-epoch training checkpoints
├── results/                 # figures, comparison outputs
├── src/
│   ├── dataset.py           # PyTorch Dataset class for paired image loading
│   ├── model.py             # SimpleUNetBaseline and NAFNetRestoration architectures
│   ├── losses.py            # L1 loss
│   ├── train.py             # training loop for both models
│   ├── validate.py          # PSNR/SSIM evaluation
│   └── split_data.py        # train/validation split utility
├── run_inference.py         # standalone script: single image in, restored image out
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Requirements:** Python 3.10+, PyTorch, NumPy, Pillow, scikit-image, matplotlib

## Usage

### Run inference on a single image

```bash
python run_inference.py --input path/to/degraded_image.npy --model nafnet --output restored.png
```

- `--model` accepts `baseline` or `nafnet`
- Input can be a `.npy` array (128×128, grayscale) or a standard grayscale image file
- Output is saved as both a `.png` (viewable) and `.npy` (raw array)

### Train a model from scratch

```bash
python src/train.py --model nafnet
```

Trains for 20 epochs, saving the best-performing checkpoint (by validation loss) to `models/`.

### Evaluate a trained model

```python
from src.validate import evaluate
# see src/validate.py for usage with a DataLoader and loaded model
```

## Method Summary

- **Data:** 3,200 paired degraded/ground-truth grayscale images (128×128 → 256×256), split into 2,880 training and 320 validation samples; 400 additional unseen samples for blind testing.
- **Preprocessing:** Data kept in native float32 scale, with a wide safety clamp rather than aggressive rescaling — preserving real noise statistics as a learnable signal.
- **Training:** Adam optimizer, learning rate 1e-4, batch size 16, 20 epochs, L1 loss.
- **Evaluation:** PSNR, SSIM, and GPU-synchronized inference timing.

## Model Architecture

Both models share an encoder-decoder U-Net skeleton with a bicubic upsampling step and residual correction:

- **Baseline:** standard convolutional blocks (Conv → ReLU → Conv → ReLU)
- **NAFNet:** blocks using LayerNorm, depthwise convolution, SimpleGate activation, and simplified channel attention — a more parameter-efficient design

## Limitations

- No ground truth available for the blind test set, so generalization there is assessed qualitatively rather than numerically
- NAFNet was trained with the same hyperparameters as the baseline for a fair comparison; further tuning (more epochs, adjusted learning rate) may close or reverse the current small performance gap
- Trained on grayscale semiconductor inspection imagery specifically; generalization to other domains untested

## License

Add your license here.

