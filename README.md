# Dual-Domain Self-Supervised Artifact Removal Framework for Photoacoustic Computed Tomography

Reconstruction artifacts under sparse detection conditions pose a major challenge to photoacoustic computed tomography (PACT). Using time-domain universal back-projection (UBP) and Fourier-domain reconstruction (FDM) images from the same sparse measurements as dual-domain inputs, we propose a self-supervised artifact removal framework built upon their complementary artifact patterns. A lightweight shared-weight three-dimensional residual convolutional network is trained separately on each dataset without clean reference targets under a composite loss combining cross-reconstruction fidelity and spatially weighted consistency. Evaluations on three-dimensional numerical vascular simulations as well as *in vivo* rat liver and human hand datasets show consistent global image-quality gains over iterative reconstruction and self-supervised baselines, achieving a peak signal-to-noise ratio (PSNR) of 26.3 dB, a structural similarity index measure (SSIM) of 0.871, and a mean vessel width error of 0.0429 mm on the simulation phantom, a contrast-to-noise ratio of 37.0 dB and a signal-to-noise ratio of 38.1 dB on the rat liver dataset, and a PSNR of 27.6 dB, an SSIM of 0.733, and a mean width error of 0.108 mm on the human hand dataset. Combined with GPU-accelerated initial reconstructions under a unified 2,500-update protocol, the complete workflow finishes in 87.2 to 174 s. Our code is available at <https://github.com/Zcdll/D2S-PACT>.

The preprint is available on [arXiv:2607.16304](https://arxiv.org/abs/2607.16304).

## Method

We reconstruct two volumes from the same sparse measurements, $Y_U$ by universal back-projection (UBP) and $Y_F$ by Fourier-domain reconstruction (FDM). During training, a shared 3D residual network processes each volume separately. The loss combines cross-reconstruction fidelity and spatially weighted consistency. At inference, the trained network estimates the artifacts in a weighted sum of the two volumes. Subtracting this estimate from the weighted sum gives the corrected volume.

![Dual-domain self-supervised artifact removal framework](figure/Method.png)

*Self-supervised training and inference with the shared 3D residual network.*

## Numerical Phantom Data

The `data/` directory contains the simulated measurements for the hemispherical-array vascular phantom. The `signals` array in `sensor_signal.npz` contains 2,048 time samples for each of 4,096 detectors. The corresponding detector coordinates are stored in `sensor_location.txt`. Selecting every eighth detector gives the 512-detector input.

![Hemispherical-array vascular phantom and reconstruction results](figure/Numerical_Phantom.png)

*Comparison of ten reconstructions from 512 detectors. The UBP reconstruction from all 4,096 detectors serves as the reference for PSNR, SSIM, and vessel width error.*

## Repository Structure

```text
.
|-- main.py
|-- reconstruction.py
|-- artifact_removal.py
|-- visualization.py
|-- data/
|   |-- sensor_signal.npz
|   `-- sensor_location.txt
|-- figure/
|   |-- Method.png
|   `-- Numerical_Phantom.png
`-- requirements.txt
```

## Installation

```bash
git clone https://github.com/Zcdll/D2S-PACT.git
cd D2S-PACT
```
```bash
conda create -n D2S_PACT python=3.9 -y
conda activate D2S_PACT
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
```
```bash
pip install -r requirements.txt
```

MB-PD and PnP-BM4D also require `sphere_integral_table.mat` and `sphere_integral_gradd_table.mat` from [GPAIR](https://github.com/ddffwyb/GPAIR/tree/c05dc94c206bdc0796cb51440d47fe8e6e80940d/data). Place both files in `MB-PD/data/` or specify their directory with `--mbpd-table-dir`.

## Usage

Select one method per run with `--method`.

```bash
python main.py --method proposed
python main.py --method svd
python main.py --method dip
python main.py --method a2a
python main.py --method n2i
python main.py --method mbpd
python main.py --method pnp
python main.py --method frangi
```

Use `--signals`, `--locations`, and `--output` to specify custom paths.

```bash
python main.py --method proposed \
  --signals data/sensor_signal.npz \
  --locations data/sensor_location.txt \
  --output output/custom_result.npy
```

The signal loader accepts `.npz` archives with a `signals` array and whitespace-delimited `.txt` matrices.

For questions, please contact [yuchengzhou25@stu.pku.edu.cn](mailto:yuchengzhou25@stu.pku.edu.cn).

## Methods

| `--method` | Description |
| --- | --- |
| `proposed` | Dual-domain self-supervised artifact removal |
| `svd` | Joint truncated singular value decomposition of UBP and FDM volumes |
| `dip` | 3D Deep Image Prior (DIP) |
| `a2a` | Zero-shot Artifact2Artifact (ZS-A2A) |
| `n2i` | Noise2Inverse with four disjoint detector subsets |
| `mbpd` | Model-based point-detector reconstruction (MB-PD) |
| `pnp` | Plug-and-play reconstruction with BM4D denoising (PnP-BM4D) |
| `frangi` | Multiscale 3D Frangi filtering |

## Reproduction Parameters

The following settings apply to the proposed method on the hemispherical-array phantom.

| Stage | Parameter | Value |
| --- | --- | ---: |
| Sampling | Detector stride | 8 |
| Acquisition | Sampling rate | 40 MHz |
| Acquisition | Sound speed | 1,500 m/s |
| Reconstruction | Voxel size | 0.1 mm |
| Reconstruction | Field of view | 25.6 × 25.6 × 25.6 mm³ |
| Reconstruction | Grid size | 256 × 256 × 256 |
| Training | Optimizer | Adam |
| Training | Learning rate | 0.001 |
| Training | Updates | 2,500 (50 epochs × 50 updates) |
| Training | Batch size | 2 patch pairs |
| Training | Patch size | 64 × 64 × 64 |
| Training | Cross-reconstruction fidelity weight $\lambda_{\mathrm{cross}}$ | 0.25 |
| Training | Consistency weight $\lambda_{\mathrm{cons}}$ | 10 |
| Training | Spatial weighting parameter $\alpha$ | 12 |
| Inference | Network input | $0.75Y_U + 0.25Y_F$ |

## Citation

```bibtex
@article{zhou2026dual,
  title   = {Dual-Domain Self-Supervised Artifact Removal Framework for Photoacoustic Computed Tomography},
  author  = {Zhou, Yucheng and Li, Shuang and Zhang, Yu and Wang, Yibing and Kim, Chulhong and Choi, Seongwook and Li, Changhui},
  journal = {arXiv preprint arXiv:2607.16304},
  year    = {2026},
  url     = {https://arxiv.org/abs/2607.16304}
}
```

## Acknowledgments

This work was supported by:

- National High-Level Hospital Clinical Research Funding (No.2025-PUMCH-C-052)
- Beijing Natural Science Foundation (No.7232177)
- National Key R&D Program of China (No.2023YFC2411700)
- Basic Science Research Program through the National Research Foundation of Korea (NRF), funded by the Ministry of Education (No.2020R1A6A1A03047902)

This work was also supported by the Biomedical Computing Platform of the National Biomedical Imaging Center at Peking University.
