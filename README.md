# GWPF

Code for *Fourier Geometric Wind Power Forecasting with Numerical Weather Prediction*. This release implements the maintained after-FFT configuration with a 9 × 64 representation, two Neural Fourier Layers, frequency-domain path mixing, and a rank-8 decoder. [Paper](https://arxiv.org/abs/2607.17095)

## Run the three test sets

From a checkout on Linux or macOS with Bash and Python 3.11 or newer:

```bash
./run.sh
```

The script creates a local Python environment, downloads and verifies the versioned data and weights, and evaluates the 2020 test set for each farm. It prints 3 h and 6 h MAE and RMSE and writes per-farm JSON under `results/test/`. The first run needs internet access and about 600 MiB of free space for the data download and extraction, plus space for PyTorch.

```bash
./run.sh --dataset 2                       # Penmanshiel only
./run.sh --smoke --device cpu              # One train, validation and test batch per farm
./run.sh --archive ./gwpf-aligned-v1.zip    # Use a downloaded copy
```

Use `GWPF_PYTHON` to select an existing environment with the [requirements](requirements.txt) installed. On Linux the default environment installs CPU PyTorch. For a CUDA environment, install PyTorch for your CUDA driver and use its Python. The data comes in one ZIP and is cached across runs. [Data release](https://github.com/shawn-sypiao/GWPF/releases/tag/data-v1) · [PyTorch installation](https://pytorch.org/get-started/locally/)

## Train from scratch

```bash
GWPF_PYTHON=/path/to/cuda-environment/bin/python ./run.sh --train --device cuda
```

Training uses seed 2026, masked MSE, batch size 128, AdamW with learning rate and weight decay both 1e-4, decoder input dropout 0.15, at most 100 epochs, and early stopping after 20 epochs without improvement. The best validation 6 h RMSE selects the checkpoint. Each farm's weights and test results are saved under `results/train/`. Training results can vary across PyTorch versions and devices.

## Reference checkpoint results

Metrics are in normalized power units. The 3 h and 6 h scores pool the valid targets across the first three and first six hourly lead times, respectively.

| Farm | Turbines | CERRA cells | Parameters | 3 h MAE / RMSE | 6 h MAE / RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kelmarsh | 6 | 16 | 77,902 | 0.3044 / 0.4273 | 0.3167 / 0.4435 |
| Penmanshiel | 14 | 20 | 78,598 | 0.2832 / 0.4217 | 0.2972 / 0.4405 |
| Hill of Towie | 21 | 21 | 79,417 | 0.3321 / 0.5006 | 0.3440 / 0.5157 |

The table reports the maintained configuration with the aligned inputs. See the paper for its original experiments. [Data schema, provenance and CERRA download](docs/DATA.md)
