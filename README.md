# MRED-Net and ResUNet for low-dose CT denoising

Burli Karthik · VIT-AP University · PyTorch

How well does a denoiser trained at 10% dose generalize to other dose levels? On the Piglet CT test slices, the residual U-Net improved mean PSNR most at its training dose. At 50% dose, PSNR decreased even though SSIM improved.

## ResUNet results

The split used 637 training, 71 validation and 142 test slices. Each test slice was evaluated at four doses against the full-dose reference. The separate timing run covered 568 inputs in 110.94 seconds. These are recorded notebook results. The package does not include images or trained weights.

| Dose | Input PSNR (dB) | Output PSNR (dB) | Change (dB) | Output SSIM |
|---|---:|---:|---:|---:|
| 5% | 31.02 | 36.85 | +5.83 | 0.9483 |
| 10% | 34.10 | 40.69 | +6.60 | 0.9670 |
| 25% | 34.39 | 35.27 | +0.88 | 0.9464 |
| 50% | 37.64 | 37.03 | -0.62 | 0.9536 |

[Detailed means](results/resunet.csv) come from the cross-dose summary in MRED-Net_Debug_Step11.ipynb (zero-based cell 1725). The split is by slice. Generalization to new subjects was not evaluated. Research use only.

## Quick check

From the repository root in a Python virtual environment, run

```sh
python -m pip install -r requirements.txt
python smoke_test.py
```

This uses random weights and synthetic inputs to check output shape, finite values and parameter count. It does not measure denoising accuracy.

## ResUNet workflow

The model learns an additive residual with three encoder and decoder stages. Training uses non-overlapping 64 × 64 patches, Adam and L1 loss. Evaluation averages overlapping patches at stride 32.

1. Use a CUDA-enabled PyTorch installation for training. Supply authorized, aligned 512 × 512 DICOM files under `data/SE19` (10%) and `data/SE4` (reference), named IM20 through IM869 with no extension. Check series mapping and alignment before running.
2. Run `python resunet/train.py` from the repository root with a fresh work directory. The script creates split tables, arrays, logs and checkpoints under `work/`.
3. Add matching files for SE24 (5%), SE14 (25%) and SE9 (50%). Run `python resunet/evaluate.py`. For evaluation alone supply `work/checkpoints/ResUNet_best.pth` and `work/dataset/metadata/test_slices.csv` with instance and filename columns from the same split.

Scripts adapt notebook cells 1677, 1678, 1681, 1683, 1685, 1719–1722, 1724, 1725 and 1733. Paths and worker settings were adjusted for local use. Full training and evaluation require external files and have not been rerun here.

## Original MRED-Net experiment

The earlier experiment used VSSM based on [YuhangLiu98/MRED-Net](https://github.com/YuhangLiu98/MRED-Net). The epoch 35 checkpoint recorded 39.19 dB mean PSNR and 0.9288 mean SSIM on **800 validation patches**. These scores cannot establish which architecture performed better because the ResUNet experiment evaluated full test slices.

[Baseline metrics](results/original.json) and [evaluation script](original/evaluate.py) are adapted from cell 1511. This is a partial recovery. The original training environment, model source and checkpoint are external dependencies. The script expects a compatible MREDnet.py exposing VSSM in `backup/experiments/mred_l1_ssim_v1/`, its selective scan dependencies, and the original paired arrays and checkpoint at the paths defined in the script. Use trusted, weights-only compatible files. Check upstream licensing before redistributing any model code.
