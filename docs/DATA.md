# GWPF data

`gwpf-aligned-v1.zip` contains the three aligned datasets and their reference weights. The runner checks the ZIP against the checksum in `tools/release_asset.json`, verifies every array and weight against the manifest, and caches the extracted data. Running `python3 reproduce.py --download-only` fetches the data without installing PyTorch. [Release and SHA-256 files](https://github.com/shawn-sypiao/GWPF/releases/tag/data-v1)

| File per farm | Contents |
| --- | --- |
| `S.npy` | Nine 3-hourly SCADA observations ending at issue time, with turbine and channel axes |
| `G.npy` | 75 m CERRA forecasts at leads +1 to +6 h, with native cell and channel axes |
| `Y.npy`, `mask.npy` | Hourly normalized power targets and binary target validity, in turbine order |
| `train.npy`, `val.npy`, `test.npy` | Anchor indices grouped by the year of their last target hour |
| `meta.json` | Channel order, normalization statistics, coordinates, native grid IDs, and time coverage |
| `pair_geometry.npy` | Normalized east offset, north offset and distance from each turbine to each CERRA cell |
| `adj.npy` | Row-normalized Gaussian adjacency of the turbines with self-loops |

The model takes the first nine SCADA channels in `S.npy` and the first seven weather channels in `G.npy`. Train years are 2016–2018, validation is 2019 and test is 2020. The CERRA cells are distinct within each farm. The Hill of Towie target mask uses the turbine power setpoint and its inlet wind direction is marked missing. The geometry and adjacency arrays are included for reuse. The model uses the aligned inputs and their derived channels.

## Historical packages

- `gwpf-complete-processed-v1.zip` contains the archived SCADA, CERRA, targets, masks, `pos.npy`, `meta.json` and `adj.npy`. The original geometry is also present under `historical_geometry/`.
- `gwpf-cerra-75m-historical-v1.zip` contains the matching preprocessed weather and metadata for researchers who already have the historical SCADA inputs.

The historical weather includes issue-time and nine-step SCADA-aligned analyses. Penmanshiel's historical 20 weather columns represent 13 distinct native cells. Use the aligned release asset for the current main model. [CERRA data request](https://github.com/shawn-sypiao/GWPF/issues/1)

## Download CERRA from CDS

The optional script extracts selected native Lambert-grid cells from 75 m CERRA GRIB files. An online request downloads the complete grid from CDS before extracting the cells. Configure a CDS API token and accept the dataset terms for online retrieval. [CDS API setup](https://cds.climate.copernicus.eu/how-to-api)

```bash
python -m pip install -r tools/cerra/requirements.txt
python tools/cerra/download_cerra.py --start 2020-01-01 --end 2020-01-07 \
  --products forecast --output data/cerra-compact --dry-run
```

Remove `--dry-run` to submit the requests, or set `--from-grib /path/to/forecast.grib` to use local GRIB. The script produces compact daily shards. The release contains the model-ready normalized tensors used by the one-command runner.

## Attribution

The SCADA data and targets derive from three public CC BY 4.0 records. GWPF aggregates and aligns the measurements, applies validity masks and normalizes the model inputs. [Kelmarsh wind farm data, Charlie Plumley and Roberta Takeuchi](https://zenodo.org/records/16807551) · [Penmanshiel wind farm data, Charlie Plumley and Roberta Takeuchi](https://zenodo.org/records/16807304) · [Hill of Towie wind farm open dataset, Alex Clerc and Elizabeth Lingkan](https://zenodo.org/records/14870023)

The weather arrays contain modified Copernicus Climate Change Service information from the CERRA height levels dataset for 2016–2020. GWPF extracted native grid cells and aligned and normalized the fields. [CERRA source and licence](https://doi.org/10.24381/cds.38b394e6)
