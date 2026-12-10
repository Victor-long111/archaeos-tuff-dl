# Archaeos Tuff DL

Code for the multitask attention residual U-Net used to propose candidate Archaeos Tuff (AT) intervals on 2D marine multichannel seismic profiles in the Christiana–Santorini–Kolumbo Volcanic Field.

> Ju, Z., Haimerl, B., Hammer, C., Hübscher, C., Dittmers, C., Hartge, M., Preine, J. Machine learning–assisted seismic interpretation of the Archaeos Tuff in the Christiana–Santorini–Kolumbo Volcanic Field: independent profile testing and geological evaluation. *Computers & Geosciences* (submitted).

The network is a residual U-Net with attention-gated skip connections, deep supervision and auxiliary edge and signed-distance-function (SDF) heads. The final configuration uses raw amplitude, envelope and RMS amplitude (Amp + Env + Rms) as input. Trained weights, seismic data, reference labels and predictions are not part of this repository.

## Installation

```bash
python -m pip install -r requirements.txt
python code/run_train.py --config configs/final_training.yaml --dry-run
```

Python 3.11 is recommended; a GPU is recommended for training. The DeepLabV3+ and SegFormer baselines additionally need `segmentation-models-pytorch`.

## Repository layout

| Folder | Content |
|---|---|
| `code/` | model, losses, data loading, augmentation, line-aware sampler, training, inference, full-line metrics |
| `preprocessing/` | seismic attributes, positive/negative patch extraction, profile-level split |
| `scripts/` | full-profile inference and evaluation |
| `configs/` | final training configuration |
| `examples/` | one-command synthetic demo of the full chain (data format → training → inference → evaluation) |
| `tests/` | data-free checks (`python -B -m unittest discover -s tests -v`) |

## Data format

Each profile is a compressed NPZ file with co-registered arrays of shape `(time samples, traces)`: `raw`, `env`, `rms` (plus the other attributes of Supplementary Table S1 if computed) and, for labeled profiles, a reference mask (1 = AT, 0 = non-AT background, 255 = ignore).

## Workflow

**1. Attributes and patches** (settings of Supplementary Table S1 and S2)

```bash
python preprocessing/Cal_attribu_NPZ.py --input-dir /path/to/line_npz --output-dir /path/to/attributed_npz
python preprocessing/Crop_Pos_patches.py --input-dir /path/to/attributed_npz --output-dir /path/to/patches
python preprocessing/Crop_Neg_patches.py --line-dir /path/to/attributed_npz --positive-dir /path/to/patches/positive --output-dir /path/to/patches
python preprocessing/make_paper_splits.py --help
```

`make_paper_splits.py` holds out the seven independent test profiles (HH06-10, HH06-14, HH06-15, HH06-17, HH06-22, MSM135-P1004, MSM135-P1018) and splits the patches of the remaining development profiles 80/20 into training and validation sets.

**2. Training**

Provide `train.txt` and `val.txt` (one absolute patch path per line), set the paths in `configs/final_training.yaml`, and run

```bash
python code/run_train.py --config configs/final_training.yaml --task 0
```

`--task 0–8` selects one run of the 3 × 3 matrix used in the paper:

| Target positive fraction | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| 0.30 (baseline) | 0 | 1 | 2 |
| 0.40 | 3 | 4 | 5 |
| 0.50 | 6 | 7 | 8 |

Settings: 140 epochs, batch size 64, AdamW (lr 1e-4, weight decay 1e-4, cosine schedule), BCE + Dice loss (0.7/0.3, positive-class weight 1.2), segmentation/edge/SDF task weights 1.0/0.1/0.7, deep-supervision weights 0.05/0.1/0.2/1.0, group normalization, dropout 0.3, line-aware sampler with at most 300 patches per profile. The checkpoint with the highest patch-level validation IoU (`checkpoints/best_model.pt`) is retained for each run.

**3. Full-profile inference**

```bash
python scripts/run_paper_inference.py --line-dir /path/to/profiles --checkpoint /path/to/best_model.pt --output-dir /path/to/predictions --profile common
```

Overlapping 256 × 256 windows (stride 128) are merged with a Hann window; the fixed score threshold is 0.5. Connected components smaller than 160 pixels, or spanning fewer than 70 traces or 6 time samples, are removed (`pred_bin_pp`). Window-wise normalization uses the validity mask stored in the NPZ or, with `--valid-from-raw`, a mask estimated from raw amplitude.

**4. Evaluation**

```bash
python scripts/evaluate_full_lines.py --reference-dir /path/to/references --prediction-dir /path/to/predictions --prediction-key pred_bin_pp --sample-interval-ms 1.0 --output /path/to/metrics.csv
```

Top/Base MAE and RMSE are computed on vertically matched traces (the predicted interval with the highest vertical IoU is used). Coverage is the percentage of reference AT traces with a vertically overlapping predicted interval; Connectivity is the longest consecutive run of matched traces divided by the number of matched traces (Supplementary Methods S4). One row per profile and run is written.

## Synthetic example

`examples/synthetic_demo.py` builds a synthetic profile (inputs and reference mask in separate directories), trains the selected network for a few steps, runs full-profile inference with the fixed settings above and writes the evaluation table. It shows the data format and the command chain without any seismic data or trained weights; the demo network is not the published model.

```bash
python examples/synthetic_demo.py --workdir demo_run --steps 60
```

About two minutes on a CPU. Outputs: `demo_run/input_lines/`, `demo_run/reference/`, `demo_run/predictions/` (NPZ and QC figures) and `demo_run/metrics.csv`.

## Notes

- Repeated runs with the same seed are not bitwise identical (cuDNN benchmark mode, non-deterministic GPU kernels).
- Reference masks used for evaluation should be kept in a separate directory from the inference inputs.

## License

MIT, see `LICENSE`.
