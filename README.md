# Detection-Aware Compression of Raw FMCW Radar Data Cubes for Multi-Agent Perception

Danial Dehghani, Seyed Khashayar Modarres, Friedemann Laue, Maximilian Lübke, Norman Franchi. Institute for Smart Electronics and Systems (LITES), FAU Erlangen-Nürnberg. *Under review.*

This repository holds the code, the trained policies and the results of the paper, on RADIal and on the UW Camera-Radar dataset (UWCR). A radar sensor shares its raw in-phase and quadrature (IQ) cubes over a rate-limited link, and a remote processor reconstructs them and runs its own detection. The codec is built to preserve the evidence a constant-false-alarm-rate (CFAR) detector needs. A proximal policy optimization (PPO) policy at the transmitter chooses, for every spectral tile, how many coefficients to keep and how finely to quantize them. At run time the policy needs neither feedback from the receiver nor a trained detection network.

All methods are compared at equal rates. AdaRadar codes every cube first, and its rate on that cube is the bit budget of the other methods.

| At 0.82 bits per complex sample (39× compression) | RADIal, 1,386 test cubes | UWCR, 3,592 test frames |
|---|---|---|
| **Proposed (PPO)** | **100%** labels, **88.9%** robust CFAR detections, **4.67** robust false peaks per map | **99.7%**, **99.1%**, **0.21** |
| AdaRadar | 99.4%, 62.1%, 12.4 | 96.9%, 69.0%, 1.34 |
| Learned ECDQ (at 0.79 and 0.80) | 95.0%, 20.0%, 0.12 | 97.6%, 67.1%, 0.05 |
| F1 of a frozen FFTRadNet | 88.1% (AdaRadar 79.8%, no compression 88.3%) | not evaluated (CFAR only) |

**Contents.**
[1 Method](#1-method) ·
[2 Folder layout](#2-folder-layout) ·
[3 Where each part of the paper is in the code](#3-where-each-part-of-the-paper-is-in-the-code) ·
[4 Trained weights](#4-trained-weights) ·
[5 Running the code](#5-running-the-code) ·
[6 Results](#6-results) ·
[7 Result files](#7-result-files) ·
[8 Reproducibility notes](#8-reproducibility-notes)

---

## 1. Method

<p align="center"><img src="figures/fig_system_framework.png" width="100%" alt="System framework"></p>

*Fig. 1 of the paper. A transmitter-side policy assigns tile-wise pruning and quantization from locally computed features. The decoder reconstructs the IQ cube for the receiver's own range–Doppler (RD) processing. Detection outcomes give a training reward only, not feedback at inference.*

The cube $X\in\mathbb{C}^{N_{\mathrm{rx}}\times M\times N}$ (RADIal: 16 × 256 × 512) is compressed to a bit budget $R\le R_{\max}$. Detection is judged by applying the same RD processing, CA-CFAR and non-maximum suppression to $X$ and to the reconstruction $\widehat X$.

### 1.1 Codec

1. **RD transform and tiles.** A unitary 2-D FFT over chirps and fast time gives the RD spectrum $Z$ of each receive channel. On RADIal, the grid is split into 64 tiles of 32 Doppler × 64 range-frequency positions.
2. **Shared-mask spectral pruning.** In tile $b$, the $k_b=\lceil\rho_b n_b\rceil$ positions with the highest energy over all receive channels are kept in *all* channels, which preserves the cross-channel phase. The mask is sent as the shorter of a bitmap with $n_b$ bits and a list of the kept positions. It costs at most $1/N_{\mathrm{rx}}$ bpcs.
3. **Noise-referenced dithered quantization.** The step follows a robust estimate of the tile's noise level, not its largest coefficient. The encoder sends the integer $i$, and the decoder reconstructs $\widehat z$ with the same dither from a shared seed:

   ```math
   \widehat\sigma_b^2=\frac{\mathrm{median}|Z_b|^2}{2\ln 2},\qquad \Delta_b=\widehat\sigma_b\,2^{6-q_b},\qquad i=\mathrm{round}\!\left(\tfrac{z}{\Delta_b}+d\right),\qquad \widehat z=\Delta_b(i-d),\quad d\sim\mathcal U[-\tfrac12,\tfrac12).
   ```

4. **Noise filling.** The decoder fills pruned positions with circular complex Gaussian noise of power $P_b$, the mean power of the pruned coefficients. This keeps the CA-CFAR background level in expectation. Filling with zeros instead depresses the reference cells and creates hundreds of false peaks per map.
5. **Power matching.** Dither adds the known power $\Delta_b^2/6$ to every kept coefficient, so kept background cells can stand out as false peaks. The decoder therefore scales each kept position to lower its channel-averaged power by $\max(0,\Delta_b^2/6-2\rho_bP_b)$. This needs no extra bits.
6. **Entropy coding and rate accounting.** The magnitude class of each integer is coded with an adaptive arithmetic code (Krichevsky–Trofimov estimator, restarted in every tile). Mantissa and sign bits are sent raw. The rate counts the coded values, the masks, 32 side bits per tile for $\Delta_b$ and $\rho_b$, 16 bits per pruned tile for $P_b$ and a 768-bit header. Rates are ideal code lengths, not the size of a written file.

### 1.2 Policy and budget rule

- **Iterations and actions.** Every tile starts at $(\rho,q)=(1,5)$. Over 12 iterations the actor picks, for all tiles in parallel, one of 21 joint actions: $`\Delta\rho\in\{0,\pm0.01,\pm0.05,\pm0.20\}`$ and $`\Delta q\in\{-1,0,1\}`$. Values are clipped to $\rho\in[0.03,1]$ and $q\in[4,7]$, and actions that clip to the same result are masked.
- **Features.** The policy sees 26 candidate encoder-side features: tile position, spectral energy and concentration, cube-level variability, five CFAR statistics of the original cube, the current allocation, the remaining iterations, the rate price $\lambda$ and two predicted outcomes. Screening on training data keeps 22 on RADIal and 23 on UWCR. They are standardized and clipped to ±5.
- **Networks.** Separate actor and critic, each with one hidden layer of 32 tanh units.
- **Budget rule.** One trained policy covers all rates through $\lambda$. For a budget $R_{\max}$, the rule evaluates 33 logarithmically spaced prices, takes the lowest one whose rate fits, and scales all $\rho_b$ by one common factor to use the remaining bits. It never lowers $q_b$, because coarser steps cause false peaks.

### 1.3 Training reward and PPO

During training only, both cubes go through the RD detector, and tile $b$ receives

```math
r_b=-8m_b-\frac{8N_m}{|\mathcal B|}-\frac{S_b}{3}-\ell_b-w F_b-\frac{W_b}{\kappa}-10\lambda\frac{B_b}{\overline B}-\frac{|\mathcal B|\,\varepsilon_b}{2\|X\|_F^2},
```

where:

- $m_b$ and $N_m$ count lost eligible labels in the tile and in the whole cube, and $S_b$ is the CFAR-score loss of the tile's labels in dB;
- $\ell_b$ counts lost robust detections;
- $F_b$ and $W_b$ count new robust peaks and new weak peaks. The weight $w$ is 4 on RADIal and 2 on UWCR, both selected on validation. $\kappa$ is the median number of detections per tile on RADIal;
- $B_b$ is the tile's bit cost, and $\overline B$ its share of a 4.6-bpcs reference budget;
- $\varepsilon_b$ is the tile's squared reconstruction error.

PPO uses clip 0.2, per-tile returns and a critic baseline. Each cube of an update gets one price $\lambda$ and six rollouts, with a leave-one-out correction of the advantages. Detection losses are rare, so each update also measures all feasible actions at one random iteration in half of the cubes, with the real codec and detector. The expected measured cost $L_{\mathrm{cost}}$ is added to the loss:

```math
L=-L^{\mathrm{clip}}+0.5L_V-\beta\mathcal H+L_{\mathrm{cost}},
```

with $\beta$ falling from 0.01 to 0.001. The evaluated policy is a running average of the network weights.

### 1.4 Training, selection and test

| | RADIal | UWCR |
|---|---|---|
| Split | by recording, as FFTRadNet and AdaRadar: 88 / 4 / 4 recordings | by sequence: 14 / 4 / 4 sequences |
| Cubes (train / validation / test) | 12,220 / 1,481 / 1,386 | 12,570 / 3,592 / 3,592 |
| Training | 1,018 updates of 12 cubes, one pass, learning rate $10^{-3}$ to $10^{-4}$ | 1,047 updates of 12 cubes, otherwise the same |
| Price range of $\lambda$ | $[0.008,5]$ | the same divided by 30, because robust detections per tile are about 30 times rarer |
| Runs compared | three, with $w=2,3,4$ | the same |
| Selected on validation | $w=4$, update 800 (80 cubes) | $w=2$, update 800 (400 frames) |

**Selection rule:** the most wins over AdaRadar in preserved labels, robust detections, robust false peaks and RD error at the six rates, then the lowest detection cost relative to uniform allocation. The factor 2 in the power matching was chosen on 240 validation cubes. The test recordings were evaluated once, after everything was frozen.

---

## 2. Folder layout

```
.
├── README.md, LICENSE, requirements.txt
├── docs/                          DATASETS.md (download and layout), THIRD_PARTY.md (FFTRadNet and AdaRadar files)
├── scripts/setup_third_party.py   verifies and places the third-party detector files
├── radar_sim/                     library: codec, receivers, data readers, policy, baselines
├── tools/
│   ├── run_radial_full.py         RADIal: training, selection on validation, test at equal rates
│   ├── run_uw_full.py             UWCR: the same, with all baselines
│   ├── run_radial_official_test.py  RADIal reference run: Learned ECDQ, BAQ and the earlier policy on the same test cubes
│   ├── run_radial_ppo_tuned.py, run_radial_ppo_sweep.py, run_radial_v*.py
│   │                              earlier runners; the runners above import their receivers, scoring and baselines
│   ├── paper_figures_radial.py    Fig. 2 and Table I
│   ├── paper_figure_qualitative.py  Fig. 3 (needs the RADIal data)
│   ├── paper_table_uwcr.py        Table II
│   ├── radial_full_gpu/           RADIal package: split, frozen policy, feature normalizer, CFAR calibration
│   ├── uw_full_gpu/               UWCR package: frozen policy, normalizer, calibration, Learned ECDQ context models
│   ├── radial_official_test_gpu/  package of the reference run, with the earlier policy
│   └── radial_ppo_tuned_gpu/      package of the earlier policy's training
├── weights/                       trained models (same files as in the packages) + SHA256SUMS.txt
├── results/
│   ├── paper_tables/              the numbers behind Fig. 2, Table I and Table II
│   └── runs/<run>/                tables of every run, including the per-cube results
├── figures/                       paper figures (PDF, PNG)
└── examples/load_trained_models.py
```

---

## 3. Where each part of the paper is in the code

| Paper | Code |
|---|---|
| III-A to III-D: transform, tiles, pruning, quantization, noise filling, power matching, rate | `radar_sim/radial_full_codec.py` (`FullPhysics.prepare`, `encode`, `rate_table`), on top of `radar_sim/radial_cap_codec.py` |
| III-D: magnitude classes and adaptive code lengths | `radar_sim/radial_v13_detection_codec.py` (`magnitude_class`, `kt_bits`) |
| III-E: features, state, 21 actions, 12 iterations | `radar_sim/radial_cap_learning.py`, `radar_sim/radial_full_learning.py` (`raw_states`, `alternatives`, `rollout`) |
| III-E: budget rule | `radar_sim/radial_full_learning.py` (`allocate`, `scale_to_budget`) |
| III-F: reward | `radar_sim/radial_full_learning.py` (`reward`) |
| III-G: PPO update, measured action costs, training loop | `radar_sim/radial_full_learning.py` (`update`, `query_actions`, `train`); networks in `radar_sim/radial_preserve_gpu_learning.py` (`DeltaPolicy`) |
| IV-A: RADIal receiver and labels | `radar_sim/radial_adaptive_gpu_physics.py`, `radar_sim/radial_compression_dataset.py` |
| IV-A: training, selection and test on RADIal | `tools/run_radial_full.py` |
| IV-B: UWCR codec grid, receiver, labels, split | `radar_sim/uw_full_codec.py`, `radar_sim/uw_detection_physics.py`, `radar_sim/uw_cfar_labels.py`, `radar_sim/uw_ramp_data.py` |
| IV-B: training, selection and test on UWCR | `radar_sim/uw_full_learning.py`, `tools/run_uw_full.py` |
| IV-C: AdaRadar | `radar_sim/radial_v18_adaradar.py`; feedback controller in `tools/run_radial_v18_followup.py` (`AdaptiveRate`) |
| IV-C: BAQ | `radar_sim/radial_v17_baselines.py` (`baq`) |
| IV-C: Learned ECDQ | `radar_sim/radial_v13_detection_codec.py` (`encode_ecdq`, `decode_ecdq`), context model in `radar_sim/radial_v14_entropy_model.py` (`ContextModel`) |
| IV-C: zero-filled reference | `radar_sim/radial_cap_codec.py` (`CapPhysics.legacy`) |
| FFTRadNet scores (mAP, F1 as in the official evaluation) | `radar_sim/radial_fftradnet_eval.py` |
| Bootstrap intervals over recordings or sequences | `tools/run_radial_full.py` (`paired_intervals`), `tools/run_uw_full.py` (`differences`) |
| V-B: the earlier policy | `tools/run_radial_ppo_tuned.py`, `radar_sim/radial_tuned_learning.py`, budget rule `project` in `tools/run_radial_ppo_sweep.py` |

---

## 4. Trained weights

All weights are in `weights/` and in the package folders where the runners load them. `weights/SHA256SUMS.txt` lists their hashes. Load them with `torch.load(path, map_location='cpu', weights_only=True)`, since they were saved on a GPU.

| File | What it is |
|---|---|
| `radial/policy.pt` | The RADIal policy of the paper: actor and critic, 22 features |
| `radial/feature_normalizer.pt` | Selected features, training mean and standard deviation, screening table |
| `radial/FROZEN_POLICY.json` | Selection rule, chosen run and update, checkpoint hash, $q$ of uniform allocation per rate |
| `radial/H0_CALIBRATION.json` | CA-CFAR threshold from 200 noise-only maps: 4.18 dB for one detection per map |
| `radial/entropy_model_v20.pt` | Context model of the Learned ECDQ baseline, trained on RADIal |
| `radial/checkpoints/` | All 33 checkpoints of the three RADIal runs |
| `uwcr/checkpoints/arm_0_update_0800.pt` | The UWCR policy of the paper: actor and critic, 23 features |
| `uwcr/feature_normalizer.pt`, `uwcr/H0_CALIBRATION.json`, `uwcr/FROZEN_CHOICE.json` | Normalizer, CFAR threshold (5.18 dB), selection rule and choice |
| `uwcr/entropy_model_uwcr.pt` | Context model of Learned ECDQ, trained on UWCR |
| `uwcr/checkpoints/` | All 33 checkpoints of the three UWCR runs |
| `radial_earlier/` | The earlier policy of Section V-B with its normalizer |

`arm_0`, `arm_1` and `arm_2` are the training runs with $w=2$, 3 and 4.

```python
# examples/load_trained_models.py (run from the repository root)
import torch
from radar_sim.radial_full_learning import DeltaPolicy
fitted = torch.load('weights/radial/feature_normalizer.pt', map_location='cpu', weights_only=True)
policy = DeltaPolicy(len(fitted['names']), torch.device('cpu'))
policy.load_state_dict(torch.load('weights/radial/policy.pt', map_location='cpu', weights_only=True)['actor'])
policy.eval()       # actor: 22 -> 32 -> 21 logits, critic: 22 -> 32 -> 1
```

---

## 5. Running the code

All commands run from the repository root.

### 5.0 Setup

1. **Environment.** Python 3.12 with the packages in `requirements.txt`. The paper runs used one NVIDIA Quadro RTX 4000 (8 GB) with the CUDA 12.6 runtime.
   ```bash
   python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
   pip install -r requirements.txt                        # install the CUDA build of PyTorch for GPU runs
   ```
2. **Datasets.** Download RADIal (raw sequences) and UWCR, and clone the RADIal repository, as described in [`docs/DATASETS.md`](docs/DATASETS.md). Neither dataset is included here.
3. **Third-party detector files (RADIal only).** Download the official FFTRadNet checkpoint and AdaRadar's 4-bit checkpoint, then run:
   ```bash
   python scripts/setup_third_party.py --radial-repo /src/RADIal \
       --fftradnet-checkpoint /path/to/FFTRadNet_RA_192_56_epoch78_loss_172.8239_AP_0.9813.pth \
       --adaradar-checkpoint /path/to/FFTRadNet_pretrained_4bit.pth
   ```
   The script checks SHA-256 hashes, converts the checkpoints to weights-only state dicts, checks that the tensors equal the ones used in the paper, and copies them into the package folders. See [`docs/THIRD_PARTY.md`](docs/THIRD_PARTY.md).

The runners work in stages and never overwrite earlier results: `--out` must not exist yet. As released, the packages hold the frozen policies and are ready for `check` and `test`. For training, take the frozen policy out of the package first (5.2 and 5.4). The training stage never reads a test cube.

### 5.1 RADIal: test of the released policy

```bash
ARGS="--dataset-root /data/RADIal --reference-root /src/RADIal --split-audit tools/radial_full_gpu/GLOBAL_SPLIT_FULL.csv --out outputs/radial_test"
python -B tools/run_radial_full.py --stage count $ARGS      # metadata only: finds the cubes and checks the split
python -B tools/run_radial_full.py --stage check $ARGS      # pre-flight on real cubes
python -B tools/run_radial_full.py --stage test  $ARGS      # 2.3 h on a Quadro RTX 4000
```

Read `test/EQUAL_RATES.csv` and `test/EQUAL_RATES_DIFFERENCES.csv` first.

### 5.2 RADIal: training from scratch

```bash
mkdir -p outputs && mv tools/radial_full_gpu/FROZEN_POLICY.json outputs/   # opens the training stage; weights/ keeps a copy
ARGS="--dataset-root /data/RADIal --reference-root /src/RADIal --split-audit tools/radial_full_gpu/GLOBAL_SPLIT_FULL.csv --out outputs/radial_training"
python -B tools/run_radial_full.py --stage check $ARGS
python -B tools/run_radial_full.py --stage train $ARGS      # 2.8 h
python -B tools/radial_full_gpu/make_test_package.py outputs/radial_training   # freezes your policy for the test stage
```

The training stage trains the three runs, writes every checkpoint, and chooses the checkpoint and the $q$ of uniform allocation on validation. Read `CHECKPOINT_RANKING.csv` and `validation/EQUAL_RATES.csv`.

### 5.3 UWCR: test of the released policy

```bash
python -B tools/run_uw_full.py --stage check --dataset-root /data/UWCR --out outputs/uwcr_test
python -B tools/run_uw_full.py --stage test  --dataset-root /data/UWCR --out outputs/uwcr_test       # 0.9 h
```

### 5.4 UWCR: training from scratch

```bash
mkdir -p outputs && mv tools/uw_full_gpu/FROZEN_CHOICE.json outputs/       # opens the training stage; weights/ keeps a copy
python -B tools/run_uw_full.py --stage check --dataset-root /data/UWCR --out outputs/uwcr_training
python -B tools/run_uw_full.py --stage train --dataset-root /data/UWCR --out outputs/uwcr_training   # 1.4 h
```

This also trains the context model of Learned ECDQ on UWCR. To test your own policy, copy `FROZEN_CHOICE.json`, `feature_normalizer.pt`, `entropy_model_uwcr.pt` and the chosen file of `checkpoints/` from the output folder into `tools/uw_full_gpu/`.

### 5.5 RADIal reference run: Learned ECDQ, BAQ and the earlier policy

```bash
ARGS="--dataset-root /data/RADIal --reference-root /src/RADIal --split-audit tools/radial_official_test_gpu/GLOBAL_SPLIT_OFFICIAL.csv --out outputs/radial_references"
python -B tools/run_radial_official_test.py --stage check $ARGS
python -B tools/run_radial_official_test.py --stage run   $ARGS      # 5.8 h
```

This run also codes AdaRadar on the 1,386 test cubes. Its AdaRadar rows equal those of 5.1 cube by cube, so both runs share one table.

### 5.6 Figures and tables from the released results (no data needed)

```bash
python -B tools/paper_figures_radial.py      # Fig. 2 and Table I
python -B tools/paper_table_uwcr.py          # Table II
```

Both read `results/runs/` and write to `outputs/`. For your own runs, use `--run` (and `--references`).

Fig. 3 needs the RADIal data and the third-party files. The camera file of the recording is optional:

```bash
python -B tools/paper_figure_qualitative.py --dataset-root /data/RADIal --reference-root /src/RADIal
```

---

## 6. Results

### 6.1 RADIal

<p align="center"><img src="figures/fig_rate_sweep_preservation.png" width="100%" alt="RADIal rate sweep"></p>

*Fig. 2. RADIal rate sweep over 1,386 test cubes: (a) labels preserved, (b) robust CFAR detections kept, (c) robust false peaks per map. The Learned ECDQ label point at 0.44 bpcs (74.1%) lies below the axis in (a).*

**Table I.** RADIal test set at equal rates $R$ (bpcs). Labels and Robust: preserved (%). False: robust false peaks per map. RD: RD error (dB). mAP and F1: frozen FFTRadNet (%).

| Method | $R$ | Labels | Robust | False | RD | mAP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| No compression | 32.00 | 100.0 | 100.0 | 0 | 0 | 92.4 | 88.3 |
| **PPO** | 0.46 | 99.8 | **81.2** | 8.98 | 3.74 | 91.2 | 87.9 |
| Uniform | 0.46 | 99.7 | 78.9 | 8.31 | 3.81 | 90.6 | 87.8 |
| AdaRadar | 0.46 | 98.5 | 49.4 | 10.6 | 4.85 | 88.6 | 71.0 |
| **PPO** | 0.82 | 100.0 | **88.9** | 4.67 | 3.30 | 90.8 | 88.1 |
| Uniform | 0.82 | 99.9 | 87.9 | 5.93 | 3.20 | 90.4 | 88.1 |
| AdaRadar | 0.82 | 99.4 | 62.1 | 12.4 | 3.75 | 90.0 | 79.8 |
| **PPO** | 1.45 | 99.9 | **93.7** | 1.36 | 2.81 | 91.0 | 88.6 |
| Uniform | 1.45 | 100.0 | 92.0 | 1.77 | 2.82 | 90.6 | 88.3 |
| AdaRadar | 1.45 | 99.7 | 76.4 | 11.0 | 2.89 | 91.0 | 85.2 |
| **PPO** | 2.11 | 100.0 | **96.3** | 0.78 | 2.18 | 91.2 | 88.8 |
| Uniform | 2.11 | 100.0 | 95.8 | 1.01 | 2.20 | 90.6 | 88.5 |
| AdaRadar | 2.11 | 99.7 | 85.3 | 8.59 | 2.38 | 91.7 | 87.1 |
| **PPO** | 3.63 | 100.0 | **98.9** | 0.32 | 1.31 | 90.8 | 88.5 |
| Uniform | 3.43 | 100.0 | 98.9 | 1.11 | 1.21 | 92.1 | 88.3 |
| AdaRadar | 3.63 | 100.0 | 95.1 | 3.37 | 1.67 | 92.1 | 88.2 |
| **PPO** | 4.63 | 100.0 | **99.8** | 0.09 | 0.77 | 91.9 | 88.3 |
| Uniform | 4.73 | 100.0 | 99.6 | 0.09 | 1.05 | 91.9 | 88.6 |
| AdaRadar | 4.73 | 100.0 | 97.6 | 0.95 | 1.57 | 91.7 | 88.3 |
| Learned ECDQ | 1.41 | 99.4 | 49.0 | 0.35 | 7.68 | 87.7 | 85.2 |
| Learned ECDQ | 2.05 | 99.9 | 77.0 | 0.50 | 4.40 | 88.4 | 87.8 |
| Learned ECDQ | 4.01 | 100.0 | 99.4 | 0.07 | 1.26 | 91.5 | 88.7 |
| BAQ | 2.02 | 99.6 | 73.7 | 19.2 | 4.44 | 93.9 | 81.7 |
| BAQ | 4.02 | 99.9 | 91.5 | 8.60 | 3.20 | 91.9 | 87.5 |
| Zero-filled | 4.07 | 100.0 | 90.1 | 272.1 | 13.61 | 94.1 | 76.9 |

**Findings**

- **Robust detections.** PPO preserves 31.8, 26.8, 17.4, 11.0, 3.8 and 2.1 points more than AdaRadar at the six rates. All 95% bootstrap intervals over the recordings exclude zero.
- **False peaks.** PPO has fewer at all six rates. Only the difference at 0.46 bpcs is not significant.
- **Perception.** At 0.82 bpcs, the frozen FFTRadNet keeps its F1 without retraining: 88.1% against 88.3% without compression and 79.8% for AdaRadar. AdaRadar has a higher mAP at 2.11 and 3.63 bpcs.
- **Low-rate false peaks.** An earlier policy could not prune below $\rho=0.25$ and lowered $q$ to 3 or 2 instead. It produced 58.6 false peaks per map at 0.80 bpcs. The present policy produces 6.8 at 0.82 bpcs without and 4.7 with power matching.
- **AdaRadar's feedback controller** does not change the comparison: 76.3% of the robust detections at 1.45 bpcs, against 76.4% with the fixed parameter.

<p align="center"><img src="figures/fig_qualitative_radial_ppo.png" width="100%" alt="Qualitative RADIal example"></p>

*Fig. 3. RADIal validation example at 1.45 bpcs. The proposed reconstruction keeps 266 of 290 robust detections with one robust false peak, against 216 and six for AdaRadar at the same rate. Both keep all three FFTRadNet objects.*

### 6.2 UWCR

**Table II.** UWCR, 3,592 frames from four held-out sequences. $R$ is the rate of AdaRadar and the budget of PPO, uniform allocation and Learned ECDQ on every frame. BAQ and the zero-filled reference have their own rates.

| Method | Budget $R$ | Rate | Labels | Robust | False |
|---|---:|---:|---:|---:|---:|
| **PPO** | 0.46 | 0.46 | 99.6 | **98.4** | 0.46 |
| Uniform | 0.46 | 0.46 | 99.2 | 95.1 | 0.55 |
| AdaRadar | 0.46 | 0.46 | 94.3 | 63.0 | 0.96 |
| Learned ECDQ | 0.46 | 0.45 | 86.8 | 47.5 | 0.06 |
| **PPO** | 0.82 | 0.82 | 99.7 | **99.1** | 0.21 |
| Uniform | 0.82 | 0.82 | 99.6 | 97.9 | 0.38 |
| AdaRadar | 0.82 | 0.82 | 96.9 | 69.0 | 1.34 |
| Learned ECDQ | 0.82 | 0.80 | 97.6 | 67.1 | 0.05 |
| **PPO** | 1.46 | 1.46 | 99.8 | **99.3** | 0.14 |
| Uniform | 1.46 | 1.46 | 99.7 | 99.0 | 0.12 |
| AdaRadar | 1.46 | 1.46 | 98.1 | 76.1 | 1.50 |
| Learned ECDQ | 1.46 | 1.43 | 99.1 | 85.3 | 0.08 |
| **PPO** | 2.11 | 2.11 | 99.8 | **99.5** | 0.09 |
| Uniform | 2.11 | 2.11 | 99.6 | 99.2 | 0.04 |
| AdaRadar | 2.11 | 2.11 | 98.6 | 80.8 | 1.35 |
| Learned ECDQ | 2.11 | 2.04 | 99.4 | 94.1 | 0.05 |
| **PPO** | 3.66 | 3.50 | 99.8 | **99.9** | 0.01 |
| Uniform | 3.66 | 3.65 | 99.7 | 99.9 | 0.00 |
| AdaRadar | 3.66 | 3.66 | 99.2 | 89.1 | 0.87 |
| Learned ECDQ | 3.66 | 3.53 | 99.7 | 99.6 | 0.00 |
| **PPO** | 5.28 | 5.08 | 99.9 | **100.0** | 0.00 |
| Uniform | 5.28 | 4.73 | 99.8 | 100.0 | 0.00 |
| AdaRadar | 5.28 | 5.28 | 99.6 | 97.6 | 0.28 |
| Learned ECDQ | 5.28 | 5.18 | 99.9 | 100.0 | 0.00 |
| BAQ | – | 2.02 | 98.9 | 82.2 | 5.45 |
| BAQ | – | 4.02 | 99.3 | 91.5 | 1.27 |
| BAQ | – | 6.02 | 99.7 | 97.5 | 0.07 |
| Zero-filled | – | 4.16 | 99.9 | 99.8 | 75.8 |

**Findings**

- **AdaRadar.** PPO preserves 35.4, 30.1, 23.3, 18.7, 10.8 and 2.4 points more robust detections and has fewer robust false peaks at all six rates. All 95% bootstrap intervals over the sequences exclude zero.
- **Learned ECDQ.** It has fewer false peaks up to 3.66 bpcs but loses many more detections at low rates. Its context model is trained on UWCR here. The model transferred from RADIal preserves up to 1.2 points less.

A label counts as preserved if a decoded detection lies within two bins of an original robust detection that supports it.

### 6.3 Limitations, as stated in the paper

- **Codec and policy.** Uniform allocation with the same codec already preserves more robust detections than AdaRadar at every rate. The policy adds 2.3, 1.0, 1.7 and 0.5 points at the four lowest rates on RADIal and 3.3, 1.2, 0.4 and 0.3 on UWCR. Most of the benefit comes from the codec.
- **Baseline coding.** AdaRadar's rate uses fixed-length values and positions. Entropy coding would lower it by 23 to 36% on RADIal. At these rates PPO still preserves more robust detections, but its RD error is up to 0.4 dB higher from 1.01 bpcs.
- **Evaluation scope.** Four test recordings per dataset, incomplete annotations, one seed, and code lengths rather than serialized payloads.

---

## 7. Result files

| Path | Content |
|---|---|
| `results/paper_tables/TABLE_RADIAL.csv` | Every method and rate on the 1,386 RADIal test cubes (Fig. 2, Table I) |
| `results/paper_tables/TABLE_UWCR.csv` | Every method and rate on the 3,592 UWCR test frames (Table II) |
| `results/paper_tables/*_rows.tex` | The rows of both tables as printed in the paper |
| `results/runs/radial_training` | Training logs of the three RADIal runs and the feature screening |
| `results/runs/radial_decoder_choice` | Eight decoder rules on 240 validation cubes. The paper uses `rho 2.00`; `subtract 0.00` is no power matching |
| `results/runs/radial_choice` | Selection on validation: ranking of all checkpoints, frozen choice, validation results |
| `results/runs/radial_test` | The RADIal test: scores at equal rates, paired differences to AdaRadar, FFTRadNet scores, per-cube and per-label results |
| `results/runs/radial_test_references` | Learned ECDQ, BAQ and the earlier policy on the same test cubes |
| `results/runs/uwcr_training` | Training logs, context model training, ranking, frozen choice, validation results |
| `results/runs/uwcr_test` | The UWCR test: scores at equal rates, paired differences, results by sequence and by frame |

Large tables are stored as `.csv.gz`. `pandas.read_csv` reads them directly. Method names: `ppo_*`, `uniform_*`, `adaradar_*`, `ecdq_*`, `baq_*`, `zero_filled`. `ppo_unmatched_*` is PPO without power matching, and `ppo_coded_*` is PPO at the lower rate AdaRadar would reach with entropy coding.

## 8. Reproducibility notes

- **Code as run.** The method, training and evaluation code is the code of the paper runs. Compared with it, only comments were edited, the feature normalizers are loaded with `weights_only=True`, private paths in the result files were replaced by `<workspace>` and `<data>`, and the scripts for the remote GPU server were left out. The figure scripts were merged into three files and reproduce the paper's tables and figures exactly.
- **RADIal labels.** The label index of RADIal drops radar frames without a camera frame. The reader now does the same for recordings that were downloaded without their video, using the event log. Before this fix, labels in 8 recordings pointed one frame too early. The official test recordings are not affected.
- **Training filter.** The policy was trained with a decoder that removes the full dither power, and the allowance $2\rho_bP_b$ was chosen afterwards on validation. `--stage train` does the same: training uses the full removal, selection and evaluation use the final rule.
- **Determinism.** Dither and noise fill are drawn from a seed derived from the record name, so encoder and decoder agree. Training seeds are fixed in the runners. GPU results can differ slightly between devices.
- **Rates.** Rates are ideal code lengths. No bitstream is written.
- **First version.** The code and results of the first version of the paper are in the git history of this repository, before this update.

## Citation

```bibtex
@unpublished{dehghani,
  author = {Dehghani, Danial and Modarres, Seyed Khashayar and Laue, Friedemann and L{\"u}bke, Maximilian and Franchi, Norman},
  title  = {Detection-Aware Compression of Raw {FMCW} Radar Data Cubes for Multi-Agent Perception},
  note   = {Under review},
  year   = {2026}
}
```

Please also cite RADIal (Rebut et al., CVPR 2022), UWCR (Gao et al., IEEE Sensors Journal 2021) and AdaRadar (Park, Chun and Seok, CVPR 2026).

## License and third-party material

Our code, trained weights and result tables are released under the [MIT License](LICENSE). This repository does **not** contain the RADIal or UWCR data, the FFTRadNet model code and weights, or AdaRadar's weights; `scripts/setup_third_party.py` places those files from your own downloads, under their owners' terms (see [`docs/THIRD_PARTY.md`](docs/THIRD_PARTY.md)). `radar_sim/radial_v18_adaradar.py` re-implements AdaRadar's DCT compressor following its Apache-2.0 code (https://github.com/jp4327/adaradar) for use as a baseline.

## Acknowledgment

This work has been supported by the Federal Ministry of Research, Technology and Space of the Federal Republic of Germany as part of the project Open6GHub+ under contract 16KIS2404, and 6G-Sensoria. The work contributes to the research within the 6G-Valley innovation cluster.
