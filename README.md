# Image Protection via CLIP Perturbation

Adds an **invisible adversarial perturbation** to a photo so that a vision encoder (CLIP ViT-L/14) no longer recognizes it as the same image. It's a first step toward protecting personal photos from AI editing and deepfake tools, which rely on encoders like CLIP to understand an image.

## How it works

1. Load the image at CLIP's native 224 px resolution.
2. Run **PGD with momentum** under an L∞ budget (ε = 8/255, 100 steps). This pushes the image's CLIP embedding as far as possible from the original.
3. An **SSIM term** in the loss keeps the protected image visually identical.
4. Check perceptual quality against fixed thresholds: **PSNR > 30 dB, SSIM > 0.95, LPIPS < 0.05**.

## Results (Phase 0, 5 test images)

| Metric | Mean |
|---|---|
| PSNR | **40.0 dB** |
| SSIM | **0.969** |
| LPIPS | **0.0086** |
| CLIP cosine similarity, original vs protected | **−0.53** (an unchanged image scores 1.0) |
| Time per image | about 5 s |

The protected images look the same to people, but their CLIP embeddings point away from the originals. 4 of 5 images passed every quality threshold; the fifth missed only the SSIM cutoff (0.934 vs 0.95).

Raw numbers: [`experiments/results/results/protection_summary.json`](experiments/results/results/protection_summary.json).

## Usage

```bash
pip install -r requirements.txt

# one image
python protect.py --input path/to/image.png --output experiments/results/

# a whole folder
python protect.py --input experiments/images/ --output experiments/results/

# custom budget, or CPU only
python protect.py --input image.png --output results/ --steps 200 --epsilon 0.0627
python protect.py --input image.png --output results/ --device cpu
```

Each run saves the protected image, a side-by-side comparison, and the metrics.

## Roadmap

`protect.py` runs Phase 0. The later phases are defined in [`src/config.py`](src/config.py):

| Phase | Adds | Steps |
|---|---|---|
| 0 | Single CLIP embedding loss + SSIM | 100 |
| 1 | Frequency-survival masking (JPEG q85 + resize) and input-diversity augmentation | 200 |
| 2 | Attention-entropy and patch-level embedding losses | 300 |
| 3 | Multi-encoder ensemble (CLIP + SigLIP + DINOv2) and purification hardening | 500 |

## Layout

| Path | Purpose |
|---|---|
| `protect.py` | Command-line entry point |
| `src/attacks/` | PGD attack and the combined loss (embedding, patch, attention entropy, SSIM) |
| `src/models/clip_encoder.py` | OpenCLIP ViT-L/14 wrapper |
| `src/eval/validate.py` | Quality and embedding-disruption validation |
| `src/utils/` | Image I/O, augmentations, PSNR / SSIM / LPIPS metrics |
