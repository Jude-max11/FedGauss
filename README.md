# FedGauss

FedGauss is a client-level differentially private federated LoRA detector for
edge intrusion detection. Each client projects its adapter update onto a public
orthonormal basis, clips the resulting coefficients, and releases either one
noisy coefficient sum per round (aggregate branch, trusted aggregator) or
individually noised coefficients (per-client branch, honest-but-curious server).
Both branches share one budget ledger, so a deployment can switch between them
without retraining.

## Repository layout

```
.
├── configs/              # experiment configurations
├── scripts/              # data preparation, batch runs, summaries, MIA audit
├── src/fedgauss/         # model, federated training, DP release, accounting
├── requirements.txt
├── pyproject.toml
└── README.md
```

The repository does not include datasets, pretrained checkpoints, or run
outputs.

## Requirements

- Python 3.9 or newer
- PyTorch 2.1 or newer (CPU is sufficient; CUDA is optional)

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

On a CPU-only machine the default PyTorch wheel pulls the CUDA libraries; the
CPU build installs faster and is enough to run everything here:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

## Quick start

The smoke test uses a small synthetic problem and needs no external data:

```bash
python -m fedgauss.run_experiment --config configs/smoke.yaml
```

A second synthetic configuration exercises the low-dimensional coefficient
release path:

```bash
python -m fedgauss.run_experiment --config configs/synthetic_subspace_dp.yaml
```

Each run writes `results/<run_name>/` with `metrics.json`, the resolved
configuration, per-round metrics, and the privacy ledger. The smoke runs finish
in seconds; a 20-round UNSW-NB15 run takes a few minutes on a CPU.

## Data

Place the public datasets under `data/`; they are not redistributed here.

| Dataset | Source | Expected files |
|---|---|---|
| UNSW-NB15 | https://research.unsw.edu.au/projects/unsw-nb15-dataset | `data/UNSW_NB15_training-set.csv`, `data/UNSW_NB15_testing-set.csv` |
| CICIDS2017 | https://www.unb.ca/cic/datasets/ids-2017.html | `data/CICIDS2017_train.csv`, `data/CICIDS2017_test.csv` |
| Edge-IIoTset | https://ieee-dataport.org/documents/edge-iiotset-new-comprehensive-realistic-cyber-security-dataset-iot-and-iiot-applications | `data/EdgeIIoT_train.csv`, `data/EdgeIIoT_test.csv` |

UNSW-NB15 ships its own train and test files. CICIDS2017 is built from
`MachineLearningCSV.zip` with an 80/20 split and a fixed seed:

```bash
bash scripts/prepare_cicids2017.sh data/MachineLearningCSV.zip
```

Edge-IIoTset ships a single ML csv (`ML-EdgeIIoT-dataset.csv`, expected here as
`data/EdgeIIoT_ml.csv`); the train and test files are built from it:

```bash
python scripts/prepare_edge_iiot.py --input data/EdgeIIoT_ml.csv
```

The script drops the raw string columns, keeps `Attack_label`, maps free text to
zero, and splits the rows 80/20 with a fixed seed. The split files used for the
reported numbers are not redistributed, so rerunning it draws a different but
equivalent pair of files from the same source.

If a UNSW-NB15 pretrained backbone is missing, train it once:

```bash
bash scripts/ensure_pretrained.sh configs/unsw_nb15.yaml
```

## Running experiments

### Non-private and private baselines

```bash
# Non-private FedLoRA
python -m fedgauss.run_experiment \
  --config configs/unsw_nb15.yaml --method fedlora --name fedlora_unsw --seed 7

# Aggregate release (main FedGauss configuration)
python -m fedgauss.run_experiment \
  --config configs/unsw_nb15_subspace_dp.yaml \
  --method fedgauss_subspace_dp --name fedgauss_unsw --seed 7

# Per-client release (no trusted aggregator)
python -m fedgauss.run_experiment \
  --config configs/unsw_nb15_subspace_dp.yaml \
  --method fedgauss_subspace_dp_perclient \
  --name fedgauss_pc_unsw --seed 7
```

The main comparison uses seeds `7 17 27 37 47`; the poisoning and stress runs
use seeds `7 17 27`.

### Other datasets and backbones

```bash
# CICIDS2017 aggregate release
python -m fedgauss.run_experiment \
  --config configs/cicids2017_subspace_dp.yaml \
  --method fedgauss_subspace_dp --name fedgauss_cicids --seed 7

# Edge-IIoT aggregate release
python -m fedgauss.run_experiment \
  --config configs/edge_iiot_binary.yaml \
  --method fedgauss_subspace_dp --name fedgauss_edge --seed 7

# Poisoning stress run
python -m fedgauss.run_experiment \
  --config configs/unsw_nb15_robust.yaml \
  --method fedgauss_subspace_dp --name fedgauss_robust_unsw --seed 7
```

### Supported methods

`fedlora`, `dp_fedlora`, `dp_fedavg`, `nbafl`, `krum_fedlora`,
`fltrust_fedlora`, `median_fedlora`, `trimmed_mean_fedlora`,
`fedgauss_subspace_dp`, and `fedgauss_subspace_dp_perclient`. They are
implemented in `src/fedgauss/federated.py`.

### Summaries and membership-inference audit

```bash
bash scripts/summarize_results.sh
python scripts/whitebox_mia.py --help
```

## Tests

```bash
pytest -q
```

## Output format

A run directory contains:

- `config_resolved.yaml`: fully resolved configuration;
- `metrics.json`: test accuracy, macro-F1, false-positive rate, MIA AUC,
  communication bytes, privacy budget, and timing;
- `round_metrics.csv`: per-round metrics;
- `privacy_ledger.csv`: budget accounting;
- `test_predictions.csv`: per-sample predictions.

## Notes

- The code is CPU-compatible. Set `run.device: cpu` or `auto` in a
  configuration to avoid requiring a GPU.
- The public basis is built from a public split that is disjoint from client
  training data and test data.
- Datasets and checkpoints are not included. They must be obtained or
  generated locally.
- The code is intended for research use, not for production deployment.

## Authors

- Wenyu Ma, Information Engineering University, Zhengzhou, China
- Xinlei Liu, Information Engineering University, Zhengzhou, China
- Tao Hu, Information Engineering University, Zhengzhou, China
- Ren Quan, Information Engineering University, Zhengzhou, China

Affiliation: Information Engineering University, Zhengzhou, China; Key
Laboratory of Cyberspace Endogenous Security & Safety of Henan Province,
Zhengzhou, China; Key Laboratory of Cyberspace Security, Ministry of Education
of China, Zhengzhou, China.

## Acknowledgement

This work was supported in part by the National Key Research and Development
Program of China under Grant No. 2024YFB2907202.

## License

MIT License. See [LICENSE](LICENSE).
