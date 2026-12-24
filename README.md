# Machine Learning-Based Prioritisation of Multi-Stage Security Alerts Using Rule-Derived Complexity Labels

Capstone 2 project by Tan Ye Zhen (23009491), Sunway University.

## Requirements

- Windows 10 or 11
- Python 3.14.10 (https://www.python.org/downloads/)

## Setup

1. Download or clone this repository.
2. Double-click `install_requirements.bat`.

This creates a virtual environment in `.venv` and installs the library versions listed in `requirements.txt`.

## Run

Double-click `run_all.bat`.

The script extracts the dataset and runs every stage in order. A full run takes about 15 to 20 minutes.

## Dataset

`dataset/alerts_csv.zip` contains the eight AIT Alert Data Set (AIT-ADS) alert files used in this project. They were generated from the raw AIT-ADS release with the authors' `analyze.py` script (event labelling disabled).

To regenerate them from the raw data:

1. Download `ait_ads.zip` from https://zenodo.org/record/8263181.
2. Clone https://github.com/ait-aecid/alert-data-set at commit `ce927dd`.
3. Extract `ait_ads.zip` into `alerts_raw` inside the cloned repository.
4. In `analyze.py`, keep `do_event_labeling = False`.
5. Run `py -3.14 -X utf8 analyze.py`.
6. Copy the eight `*_alerts.txt` files from its `alerts_csv` folder into `dataset/alerts_csv` in this repository.

## Pipeline

| Stage | Script | Output |
|---|---|---|
| 1 | `stage1_build_schema.py` | Combined alert table |
| 2 | `stage2_interarrival.py`, `stage2_phase_timeline.py` | Alert timing and attack-phase analysis |
| 2 | `stage2_build_windows.py` | 300-second incident windows |
| 3 | `stage3_signature_mapping.py` | Signature-to-stage mapping |
| 3 | `stage3_label_context.py` | Complex and Routine labels with sensitivity analysis |
| 4 | `stage4_build_features.py` | Individual-alert and short-window features |
| 5 | `stage5_train_evaluate.py` | LOSO-CV results for both classifiers and the severity-tier baseline |
| 5 | `stage5_robustness.py` | Threshold and aggregation robustness check |
| 5 | `stage5_wilcoxon_all_metrics.py` | Wilcoxon tests on macro-F1, precision and recall |
| 6 | `stage6_routing_demo.py` | Routing reports for fox, wheeler and wilson |
| 7 | `stage7_report_figures.py`, `stage7_feature_importance.py` | Report figures |

Intermediate tables are saved in `data/`. Results, figures and routing reports are saved in `results/`.


## Expected Results

| Item | Value |
|---|---|
| Alerts | 2,655,821 |
| Windows | 9,415 |
| Complex windows | 30 |
| Short-window classifier macro-F1 | 0.767 ± 0.136 |
| Individual-alert classifier macro-F1 (default threshold) | 0.492 ± 0.015 |
| Individual-alert classifier macro-F1 (tuned threshold) | 0.698 ± 0.165 |
| Severity-tier baseline macro-F1 | 0.342 ± 0.148 |
| Windows escalated (short-window / baseline) | 33 / 4,474 |
| Wilcoxon p-value, both classifiers vs baseline | 0.0078 |

## Configuration Files

- `config/severity_tiers.csv`: severity tier assigned to each signature code
- `config/signature_list_for_stage_mapping.csv`: signature codes and descriptions used for stage mapping
- `config/aitads_prioritisation.txt`: per-phase detection table output by the AIT-ADS `analyze.py` script

## Dataset Licence and Citation

The files in `dataset/alerts_csv.zip` are derived from the AIT Alert Data Set (AIT-ADS) by M. Landauer, F. Skopik and M. Wurzenberger, licensed under the Creative Commons Attribution 4.0 International licence (https://creativecommons.org/licenses/by/4.0/). The original data is available at https://doi.org/10.5281/zenodo.8263181. The alert files were generated from the original JSON files using the authors' analyze.py script with event labelling disabled.

If you use the AIT-ADS, cite the following publications:

M. Landauer, F. Skopik, and M. Wurzenberger, "Introducing a new alert data set for multi-step attack analysis," in Proc. 17th Cyber Secur. Experimentation Test Workshop (CSET), 2024, pp. 41–53, doi: 10.1145/3675741.3675748.

M. Landauer, F. Skopik, M. Frank, W. Hotwagner, M. Wurzenberger, and A. Rauber, "Maintainable log datasets for evaluation of intrusion detection systems," IEEE Trans. Dependable Secure Comput., vol. 20, no. 4, pp. 3466–3482, 2023.
