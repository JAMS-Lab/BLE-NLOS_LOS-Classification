# BCS-RGN

This repository evaluates BLE line-of-sight (LOS) and non-line-of-sight
(NLOS) classification using ten held-out-distance folds. Each training
entry point runs all ten folds unless you specify a subset.

| Script | Paper experiment | Default directory under `results/` |
| --- | --- | --- |
| `run_main.py` | Full BCS-RGN at alpha = 0.01 | `main/` |
| `run_alpha_sensitivity.py` | Effect of the geometric loss weight | `alpha_sensitivity/` |
| `run_ablations.py` | Five input, fusion and model variants | `ablations/` |
| `visualize_signals.py` | Phase and fusion statistics for LOS and NLOS examples | `signal_visualization/` |

[Setup](#windows-x64-setup) / [Activate](#activate-the-environment) / [Inputs](#inputs) / [Run the experiments](#run-the-experiments) / [Options](#shared-options) / [Results](#reading-the-results)

## Windows x64 setup

Open a Conda-enabled PowerShell. **These examples use the D: drive**
with the project in `D:\BCS-RGN` and the raw logs in `D:\log`.
You can run the commands from any starting directory. If you saved the
project elsewhere, replace `D:\BCS-RGN` in each `cd` command with the
full path to your project folder. Keep the quotes if the path contains spaces.

Run setup once. It requires internet access and an NVIDIA driver compatible
with CUDA 12.1.

> **Slow or unstable connection?** Before running setup, download the
> [PyTorch 2.5.1 CUDA 12.1 wheel (about 2.4 GB)](https://download.pytorch.org/whl/cu121/torch-2.5.1%2Bcu121-cp310-cp310-win_amd64.whl)
> and save it as `torch-2.5.1+cu121-cp310-cp310-win_amd64.whl` in the project
> root beside `setup_env.ps1`.

```powershell
cd "D:\BCS-RGN"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup_env.ps1
```

### Activate the environment

Immediately after setup, run `conda activate bcs-rgn` in the same window.
Conda activation leaves the working directory unchanged.

In each new PowerShell session, enter the project folder and activate the
environment. This example starts the main experiment from `D:\BCS-RGN`.

```powershell
cd "D:\BCS-RGN"
conda activate bcs-rgn
python .\run_main.py
```

The prompt should now start with `(bcs-rgn)`. To confirm the active
environment, run `$env:CONDA_DEFAULT_ENV` and check that it prints
`bcs-rgn`. You can now [prepare the data](#inputs) or
[run the experiments](#run-the-experiments).

### Installation details

Setup reuses Python 3.10 and pip in `bcs-rgn` when available. You can
install individual packages in that environment and rerun the script.
Pip keeps matching versions and resolves missing dependencies. Versions
that differ from the project pins may be replaced.

Setup uses installed torch 2.5.1+cu121 first, then the local wheel after
SHA256 verification, then the download URL if the wheel is absent.
Other missing packages may still need internet access. Setup runs pip check,
imports the dependencies and tests CUDA. It does not start training.

For an existing clean 64-bit CPython 3.10 environment, use
`python -m pip install -r .\requirements.txt` instead of creating a Conda environment.

The reference run used Python 3.10.22, torch 2.5.1+cu121, a GeForce RTX 3090
and driver 591.86. The YAML permits other 3.10 patch releases. The wheel
hash comes from the reference installation. This is a direct dependency
list, not a full lock of transitive dependencies.

## Inputs

Download the published Outdoor IQ logs and unpack them next to the code.
Keep the original 60 block directories and their filenames.

```text
workspace/
  log/
    outdoor_kw45_log/
      kw45_<timestamp>_<distance>_<condition>_200_<repeat>/
        <timestamp>_iq.txt
  BCS-RGN/
    Preprocess_data.py
    run_main.py
    ...
```

Run the following command once from BCS-RGN to prepare the data separately.

```powershell
python .\Preprocess_data.py
```

With default inputs, training and signal analysis also run this check.
Keep the IQ logs available. `data/checksums.json` stores SHA-256 hashes
of the IQ file contents keyed by relative path,
and of each prepared file. Unchanged inputs and outputs are reused.
A changed IQ file, missing output or absent record triggers a fresh build
in a temporary directory. The script replaces the prepared files after
validation and updates the record last. Existing training results under
`results/` are left untouched. Use a fresh result directory after changing data.

The published dataset produces 11,760 samples from 60 blocks under `data/`.

- `cs_measurements.npz` contains CFR windows, labels and block metadata.
- `splits/` contains a manifest and ten distance-held-out folds. Each fold
  contains 9,408 training, 1,176 validation and 1,176 test samples.
- `config/experiment_config.json` records model settings and input fingerprints.

Use `--raw-root` to select a different IQ directory and `--out` for an
output directory. Run preprocessing explicitly to refresh custom inputs.
For custom destinations, pass the three input options shown below to training.
No prior experiment files are required.

## Run the experiments

Run each command from the project root in the activated environment.
Run the main model first so the other summaries can include it. Wait for
each command to finish successfully before continuing.

```powershell
python .\run_main.py
python .\run_alpha_sensitivity.py
python .\run_ablations.py
python .\visualize_signals.py --data-only
```

These commands use the default output directories. For repeat runs choose
a new `--out` directory for each script. The examples below are independent
alternatives. Use `--help` on any entry point to list its accepted arguments.

### Main model

`run_main.py` trains BCS-RGN with cross-entropy plus 0.01 times the mean
matched Log-Euclidean distance. It uses the reference seed (42) and a fresh
model per fold. The main entry point has no `--alpha` option.

If the inputs remain in a separate project, use this PowerShell example
to run one fold without copying them. Replace the source path as needed.

```powershell
$src = "..\datasets\BCS-RGN\data"
$inputs = @(
    "--run-dir", "$src\config",
    "--split-dir", "$src\splits",
    "--measurements", "$src\cs_measurements.npz"
)
python .\run_main.py @inputs --fold 1 --out .\results\trial_main
python .\run_alpha_sensitivity.py @inputs --fold 1 --alpha 0.001 0.1 --main-dir .\results\trial_main --out .\results\trial_alpha
```

### Alpha sensitivity

`--alpha` accepts one or more of `0.001 0.005 0.05 0.1 0.5 1`. By default
the script trains all six independently. For the seventh point (0.01),
it reads the completed main run from `results/main/` or `--main-dir`.
If the default main run is absent, the sweep reports only the trained
values. A supplied reference must cover the requested folds and match the
data and protocol. The sweep never retrains 0.01.

### Ablations

Use `--method` followed by one or more IDs. Omit it to run all five.

| ID | Change relative to the full model |
| --- | --- |
| `RAW_CFR79` | Use the 79-tone raw channel frequency response input. |
| `COHERENT_MEAN` | Replace path fusion with the coherent mean. |
| `HPD_ONLY` | Retain only the observed Hermitian positive-definite (HPD) features. |
| `DUAL_RM_ONLY` | Use only the two RM branches for classification. |
| `SINGLE_RM` | Share one RM across both class-distance calculations. |

```powershell
python .\run_ablations.py --method RAW_CFR79 COHERENT_MEAN --fold 1 2 --out .\results\fusion_trial
python .\run_ablations.py --method HPD_ONLY --out .\results\hpd_trial
python .\run_ablations.py --a-only-dir .\results\hpd_trial --out .\results\remaining_ablations
```

The last command reuses the preceding HPD-only result and trains the other
four variants. Do not explicitly select `HPD_ONLY` with `--a-only-dir`.

### Signal analysis

This script exports descriptive statistics without training a classifier.
Use `--data-only` for later plotting. Otherwise it renders example figures
in PNG and PDF by default. These figures may differ from the paper layout.

```powershell
python .\visualize_signals.py --data-only --examples-per-class 3 --out .\results\signal_tables
python .\visualize_signals.py --raw-root "..\log\outdoor_kw45_log" --formats png svg --out .\results\signal_examples
```

- `--measurements` selects the measurement NPZ. Setting `--raw-root` reads raw IQ instead.
- `--examples-per-class` selects 1 (default) or 3 examples per class and distance.
- `--formats` accepts one or more of `png pdf svg`. Use `--out` to change the destination.

## Shared options

| Argument | Meaning and scope |
| --- | --- |
| `--run-dir` | Input directory containing `experiment_config.json`. |
| `--split-dir` | Directory containing the split manifest and fold files. |
| `--measurements` | Path to the measurement NPZ file. |
| `--fold` | Fold IDs equal held-out distances in metres. `--fold 2 10` selects 2 m and 10 m. |
| `--device` | `cuda` (default) or `cpu`. |
| `--cpu-threads` | CPU thread count, default 2. |
| `--out` | Destination for this invocation. Choose a fresh folder outside the input directories. |
| `--main-dir` | Main output root for sensitivity and ablation experiments. Defaults to `results/main/` when available. |
| `--dry-run` | Ablations only. Print worker commands without training or checking data. |

The first three rows refer to the paths in [Inputs](#inputs). Signal
analysis accepts only the options in its own section.

Early stopping defaults are `--epochs 200`,
`--min-epochs 30`, `--patience 10` and `--min-delta 0.0001`.
Set `--min-epochs` to at least 30 for all training runs.

## Reading the results

- Start with `config.json` for the run settings and completion status.
  Check fold coverage before comparing partial runs with the paper.
- `summary.csv` aggregates test metrics across the selected folds.
  `by_distance.csv` preserves the held-out distance for each test result.
  Balanced accuracy (BA) is a fraction in these tables.
- Sensitivity and ablation runs also write `comparison.csv`
  with BA in percent by distance and a mean column. Check that the main
  reference is present before using the table for a full comparison.
- Main fold files are under `main/folds/fold_01/` and subsequent folds.
  Sensitivity runs use `alpha_sensitivity/alpha_<value>/folds/fold_01/`.
  Ablations use `ablations/<method>/fold_01/` and store worker tables under `records/`.
  Use `predictions.csv` for sample-level analysis and filter to
  `split=test` for held-out predictions. Model and training files vary by method.
- Signal analysis writes `summary_by_distance_class.csv`, `summary_by_block.csv`,
  `phase_by_unique_frame_path.csv`, `phase_histograms.csv`, `fusion_by_window.csv`,
  `example_selection.csv` and example data under `per_distance/`.
  Overlapping windows from the same block are not independent trials.
