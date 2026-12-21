# Scene-Anchored Diffusion Residuals for Underwater Image Enhancement

The full SDR-UIE model will be released after publication. The training and inference scripts require the model. The evaluation code can be used independently.

## Recommended Environment

- [ ] Python 3.11
- [ ] PyTorch 2.13.0
- [ ] torchvision compatible with the installed PyTorch version
- [ ] OpenCV and scikit-image
- [ ] LPIPS 0.1.4
- [ ] clean-fid 0.1.35

Install dependencies:

```bash
pip install -r requirements.txt
```

## Datasets

Organize paired training and test images as follows. Use the same layout for UIEB90.

```text
SDR-UIE/
├── Traindata/
│   └── LSUI400/
│       ├── train/
│       │   └── image_1.jpg
│       └── trainGT/
│           └── image_1.jpg
├── Testdata/
│   └── LSUI400/
│       └── testimage/
│           └── image_1.jpg
└── TestdatasetGT/
    └── LSUI400/
        └── image_1.jpg
```

## Results

### Visualization Results

![SDR-UIE](Figs/image.png)

### Quantitative Results

Full-reference results of SDR-UIE on paired underwater image enhancement datasets:

| Dataset | PSNR | SSIM | LPIPS | FID |
| ------- | :--: | :--: | :---: | :--: |
| EUVP515 | 30.82 | 0.908 | 0.111 | 19.22 |
| LSUI400 | 29.07 | 0.926 | 0.090 | 21.40 |
| UIEB90 | 23.59 | 0.909 | 0.103 | 28.16 |
| UFO120 | 28.71 | 0.875 | 0.119 | 38.33 |

PSNR and SSIM are computed on all three RGB channels at 256 × 256 resolution. The LSUI model was also evaluated on EUVP515 and UFO120.
