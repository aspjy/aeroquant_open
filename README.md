# AeroQuant

### Forecasting regional airspace demand from the current airspace situation

PyTorch implementation of **AeroQuant**, a probabilistic forecasting model from *Forecasting Regional Airspace Demand from the Current Airspace Situation: A Continuous Quantile Learning Study* (KDD 2027 AI for Science).

[Getting Started](#7-getting-started) · [Demo Data](#8-demo-data) · [Citation](#12-citation)

## 1. Introduction

AeroQuant maps a current set of aircraft states to continuous conditional quantile functions for the **Approach Airspace (AP)** and **Airspace Control Region (AC)**. The model estimates regional demand for the next 15, 30, 60, or 90 minutes under two target definitions.

- **Interval demand** counts distinct aircraft present in a region during `(t, t + H]`.
- **Instantaneous demand** counts aircraft present in a region at the forecast valid time `t + H`.

### Results

Conditional-median MAE on the full test set, as reported in Table 1 of the paper.

#### Approach Airspace (AP)

| Task | PDST | DLinear | TimesNet | iTransformer | DeepSets | SetTransformer | AeroQuant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Int15` | 2.4039 | 2.0555 ± 0.0022 | 1.9171 ± 0.0049 | 1.9610 ± 0.0079 | 1.4185 ± 0.0418 | 1.7583 ± 0.1336 | **1.2937 ± 0.0272** |
| `Int30` | 3.1709 | 3.0141 ± 0.0055 | 2.6990 ± 0.0133 | 2.7430 ± 0.0054 | 2.1923 ± 0.1523 | 2.4852 ± 0.0383 | **2.0273 ± 0.0740** |
| `Int60` | 4.7105 | 4.5045 ± 0.0042 | 3.9647 ± 0.0280 | 3.7864 ± 0.0049 | 3.3191 ± 0.0745 | 3.8549 ± 0.1549 | **3.2652 ± 0.1096** |
| `Int90` | 6.1024 | 5.7143 ± 0.0539 | 5.4578 ± 0.0714 | 4.7739 ± 0.0465 | 4.6595 ± 0.4625 | 4.7405 ± 0.2045 | **4.3105 ± 0.3928** |
| `Ins15` | 1.6273 | 1.6609 ± 0.0033 | 1.6112 ± 0.0037 | 1.6280 ± 0.0090 | 1.3425 ± 0.0238 | 1.3593 ± 0.0102 | **1.3215 ± 0.0195** |
| `Ins30` | 1.6278 | 1.7190 ± 0.0017 | 1.6724 ± 0.0018 | 1.6693 ± 0.0143 | **1.4900 ± 0.0110** | 1.5853 ± 0.0136 | 1.5106 ± 0.0071 |
| `Ins60` | 1.6259 | 1.7230 ± 0.0015 | 1.7067 ± 0.0029 | 1.6935 ± 0.0088 | **1.5715 ± 0.0104** | 1.6004 ± 0.0277 | 1.5800 ± 0.0049 |
| `Ins90` | 1.6268 | 1.7274 ± 0.0015 | 1.7140 ± 0.0078 | 1.7130 ± 0.0054 | **1.5998 ± 0.0094** | 1.6502 ± 0.0538 | 1.6062 ± 0.0094 |

#### Airspace Control Region (AC)

| Task | PDST | DLinear | TimesNet | iTransformer | DeepSets | SetTransformer | AeroQuant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Int15` | 4.5907 | 3.8489 ± 0.0078 | 3.6393 ± 0.0169 | 3.6871 ± 0.0179 | 1.7190 ± 0.1346 | 2.9182 ± 0.0580 | **1.4641 ± 0.0416** |
| `Int30` | 5.9591 | 5.7432 ± 0.0040 | 5.3308 ± 0.0223 | 5.2503 ± 0.0096 | 3.0108 ± 0.2050 | 4.2558 ± 0.1539 | **2.5618 ± 0.0198** |
| `Int60` | 8.5106 | 9.2705 ± 0.0139 | 8.4338 ± 0.0157 | 7.7846 ± 0.0431 | 5.5298 ± 0.1742 | 6.4557 ± 0.1327 | **4.9489 ± 0.1762** |
| `Int90` | 10.7328 | 12.1613 ± 0.0256 | 11.3849 ± 0.1899 | 10.0353 ± 0.0233 | 8.1964 ± 0.2543 | 8.4420 ± 0.4449 | **6.9595 ± 0.1826** |
| `Ins15` | 2.9900 | 3.1583 ± 0.0046 | 3.0717 ± 0.0015 | 3.1613 ± 0.0406 | 1.8485 ± 0.0125 | 2.1399 ± 0.0598 | **1.7807 ± 0.0384** |
| `Ins30` | 2.9895 | 3.6345 ± 0.0108 | 3.4619 ± 0.0028 | 3.4716 ± 0.0138 | 2.5108 ± 0.0389 | 2.7354 ± 0.0407 | **2.4324 ± 0.0297** |
| `Ins60` | 2.9876 | 3.7265 ± 0.0006 | 3.6887 ± 0.0093 | 3.5779 ± 0.0262 | 3.2945 ± 0.0091 | 3.0376 ± 0.0548 | **2.9400 ± 0.0134** |
| `Ins90` | 2.9907 | 3.7681 ± 0.0049 | 3.8627 ± 0.0234 | 3.8027 ± 0.0265 | 3.4927 ± 0.0773 | **2.9776 ± 0.0373** | 3.0105 ± 0.0682 |

## 2. Motivation

Regional counts omit aircraft motion and proximity to airspace boundaries. Both matter for near-term demand. Aircraft already inside a region contribute to occupancy, while aircraft approaching the boundary may enter during the forecast window.

<p align="center">
  <img src="./figure/banner.png" alt="State-to-demand forecasting from aircraft observations, with interval and instantaneous targets and inference-time quantile queries" width="900">
</p>

## 3. Key Idea

For a given demand definition and horizon, AeroQuant takes an unordered set of aircraft states and returns one quantile function for each region. Query `q0.50` for the median or `[q0.05, q0.95]` for a central 90% prediction interval. Higher quantiles can be used when underprediction carries a greater cost.

## 4. Aircraft-State Representation

Each aircraft state is an **18-dimensional vector** with the following feature groups.

| State group | Dimensions | Components |
| --- | ---: | --- |
| Location | 3 | Latitude, longitude, barometric altitude |
| Kinematics | 3 | Ground speed, vertical speed, heading |
| Control intent | 2 | Dialed speed, dialed altitude |
| Boundary interaction | 6 | Distance, approach factor, and membership for AP and AC |
| Temporal context | 4 | Cyclical hour and minute encodings |

See the [feature order](data/README.md#feature-order) for the input column names.

## 5. Model

1. **Grouped aircraft encoder.** A separate MLP encodes each feature group, and a fusion network combines the embeddings for each aircraft.
2. **Masked self-attention.** Attention and a feed-forward network model interactions among valid aircraft. Mini-batches are padded to the largest set in the batch.
3. **Count-preserving regional aggregation.** A global sum represents overall traffic scale. A gated, region-specific residual adds evidence for AP or AC.
4. **Monotone spline quantile heads.** A median-centered spline per region yields continuous, ordered, nonnegative demand quantiles.

Training combines Gauss–Legendre CRPS with Huber loss on the median. Evaluation fits a residual correction for each requested quantile and region on validation data, then restores quantile order for each test forecast.

## 6. Repository Structure

```text
aeroquant_open/
├── dataloader.py
├── model.py
├── module.py
├── train.py
├── test.py
├── utils.py
├── requirements.txt
├── LICENSE
├── optDir/
│   └── opt.json
├── data/
│   ├── aeroquant_demo*.pkl   # Eight files, each with two regional labels
│   └── README.md
├── figure/
│   └── banner.png
├── examples/
│   └── make_toy_data.py
└── tools/
    └── export_processed_data.py
```

## 7. Getting Started

### 7.1 Installation

Use Python 3.11 or newer. Clone the repository and install the dependencies.

```bash
git clone https://github.com/aspjy/aeroquant_open.git
cd aeroquant_open
python -m pip install -r requirements.txt
```

### 7.2 Training

```bash
python train.py --opt optDir/opt.json --task Int15
```

Training saves the checkpoint with the lowest validation loss and writes `training_history.csv`. Use `--cpu` for CPU training and `--epochs 2` for a test run. The [task table](#8-demo-data) lists the accepted values of `--task`.

### 7.3 Evaluation

```bash
python test.py --opt optDir/opt.json --task Int15 --checkpoint checkpoints/best_model.pt
```

Both commands default to `Int15`. The default output directory is `checkpoints/` for `Int15` and `checkpoints/<task>/` for the other tasks. Omit `--checkpoint` to use the default path for the selected task. Evaluate the checkpoint with the same 18-feature dataset used for training.

Evaluation saves predictions to `test_predictions.csv` and scores to `test_metrics.json`. The CSV includes observed demand and raw and calibrated quantiles by timestamp and region. The default evaluation measures mean absolute coverage error (MACE) at 19 quantile levels from 0.05 to 0.95 in steps of 0.05. Use `--quantiles 0.2 0.8 0.9` to evaluate a custom set of levels. The median is included for MAE and RMSE.

## 8. Demo Data

| Forecast horizon | Interval demand | Instantaneous demand | Regions per task |
| --- | --- | --- | --- |
| 15 minutes | `Int15` | `Ins15` | AP, AC |
| 30 minutes | `Int30` | `Ins30` | AP, AC |
| 60 minutes | `Int60` | `Ins60` | AP, AC |
| 90 minutes | `Int90` | `Ins90` | AP, AC |

The eight demo files cover **16 task–region combinations**. Each file contains **400 training, 50 validation, and 50 test snapshots** in chronological order. For a given horizon, the interval and instantaneous tasks share the same one-minute-grid query times and aircraft-state inputs. Each query and its forecast target lie in the same chronological partition.

```text
X[i]          [number_of_aircraft_at_query_i, 18]
y             [500, 2] in [AP, AC] order
timestamps    500 query timestamps
feature_names 18 ordered input column names
split         train, validation, or test for each query
metadata      task, forecast horizon, target order, and split sizes
```

See the [data README](data/README.md) for the file list and the format for custom datasets.

### Synthetic Example

```bash
python examples/make_toy_data.py --task Ins90
python train.py --opt examples/toy_data/opt.json --task Ins90 --epochs 2 --cpu
python test.py --opt examples/toy_data/opt.json --task Ins90 --cpu
```

The example writes 100 synthetic snapshots and `opt.json` to `examples/toy_data/`.

## 9. Experimental Setting

| Setting | Default |
| --- | ---: |
| Group embedding width | 32 |
| Hidden dimension | 128 |
| Attention heads | 4 |
| Dropout | 0.1 |
| Spline segments | 6 |
| Batch size | 64 |
| Optimizer | AdamW |
| Initial learning rate | 0.0001 |
| Learning rate decay | Halve after 3 epochs without validation improvement |
| Weight decay | 0.0001 |
| Maximum epochs | 100 |
| Early-stopping patience | 12 |
| Gradient clipping | 1.0 |
| CRPS quadrature nodes | 32 |
| Median Huber loss weight | 0.5 |

For demo training, each regional median starts at the median target value of its training split.

## 10. Experiments in the Paper

- Median forecast MAE against PDST, time-series models, and set-based models
- CRPS for continuous quantiles and fixed-quantile, Poisson, and negative binomial heads
- Quantile coverage before and after calibration and forecast loss under asymmetric costs
- Ablations of aircraft-state inputs, encoder, attention, pooling, and training objective

## 11. Data Availability

The full operational surveillance dataset contains air traffic control (ATC) information. This repository provides only the [processed demo datasets](data/).

The demo datasets are provided for code verification and to illustrate the data format. See the manuscript for details on the operational dataset used in the study.

## 12. Citation

KDD 2027, August 1–5, 2027, San Jose, CA, USA.

```bibtex
@inproceedings{wang2027aeroquant,
  title     = {Forecasting Regional Airspace Demand from the Current Airspace Situation: A Continuous Quantile Learning Study},
  author    = {Wang, Bin and Liu, Anqi and Birahmani, Hina and Cao, Yuan
               and Jiang, Guiyuan and Yu, Yanwei and Hong, Feng
               and Wang, Dexian and Li, Tianrui},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD 2027)},
  year      = {2027},
  month     = aug,
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  location  = {San Jose, CA, USA},
  isbn      = {979-8-4007-3134-1},
  numpages  = {12},
  doi       = {10.1145/3862868.3871697},
  url       = {https://doi.org/10.1145/3862868.3871697}
}
```

## 13. License

The AeroQuant source code is licensed under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](LICENSE).

## 14. Contact

Corresponding authors are Feng Hong and Dexian Wang.
