# Results: notebook v7.1

Everything in this folder was produced by one run of
[`notebooks/CBFRL_Nav_7_1.ipynb`](../../notebooks/CBFRL_Nav_7_1.ipynb). No file was edited by hand.

## The run

| | |
|---|---|
| Date | 2–3 October 2026 |
| Platform | Kaggle, CPU only (4 cores, no GPU) |
| Wall time | about 9.8 hours |
| Software | Python 3.12.13, numpy 2.0.2, pandas 2.3.3, torch 2.10.0 (CPU), gymnasium 1.2.0, stable-baselines3 2.9.0 |
| Validation | 29/29 tests passed before training |
| Trained runs | 39 runs reused from v7 and 12 new runs (Study 3B) |
| Training seeds | 3 per configuration |
| Test scenarios | 120 per difficulty (easy, medium, hard), disjoint from training and checkpoint selection |

Runs reused from earlier sessions were only kept if re-evaluating them reproduced their earlier
results exactly; otherwise they were recomputed. `reproducibility_manifest.json` lists every run ID,
seed, configuration and software version.

## Contents

```
v7_1/
├── tables/                        # numbered result tables and per-episode data
├── figures/                       # all figures (PNG)
├── reproducibility_manifest.json  # seeds, configurations, run IDs, software versions
├── project_config.json            # full configuration of the run
├── runtime_benchmark.json         # CBF solver and control-loop timing
├── final_summary.txt              # summary computed from the tables by the notebook's last cell
└── MANIFEST.csv                   # every file the run wrote, with sizes
```

`MANIFEST.csv` also lists the files under `runs/` and `onnx/` (trained models, checkpoints, logs).
Those are not stored in this repository because of their size.

## Tables

| File | Contents |
|---|---|
| `table1_environment_cbf_params` | environment and CBF filter parameters |
| `table2_rl_training_params` | PPO and training parameters |
| `table3_overall_performance` | all architectures, all difficulties pooled |
| `table4_performance_by_difficulty` | all architectures, per difficulty |
| `table5_computational_performance` | runtime per control step |
| `table6_pairwise_statistical_tests` | paired Wilcoxon tests against `L1`, Holm–Bonferroni corrected |
| `table7`, `table7b` | out-of-distribution test and retention |
| `table8_residual_limit_sweep` | `L1_RL_CBF` across residual bounds |
| `table9`, `table9b` | Study 2A: braking vs steering authority, with paired tests |
| `table10`, `table10b` | Study 2B: ORCA nominal, with paired tests |
| `table11`, `table11b`, `table11c` | crowd-size sweep, breaking points, spawn redraw rates |
| `table12_scenario_transfer` | circle crossing vs square crossing vs random goals |
| `table13`, `table13b` | required bound per nominal, with paired tests against r = 1.2 |
| `table14`, `table14b`, `table14c` | Study 3B: trained in square crossing, paired tests, required-bound intervals |
| `table15`, `table15b` | required bound predicted before training, and its coverage |
| `table16`, `table16b` | early training: success over the first 200k steps |
| `shield_ablation` | `L1_RL_CBF` evaluated with and without its filter |
| `baselines_summary` | straight-line and ORCA baselines |
| `state_analysis_*` | per-state feasibility and required-bound analysis (circle and square crossing) |
| `*_per_episode` | one row per evaluated episode; every table above can be recomputed from these |

## Figures

| Files | Contents |
|---|---|
| `fig01`–`fig16` | main study: architecture diagram, trajectories, success and collision, clearance, intervention, efficiency, training curves |
| `fig17`, `fig20a` | Study 2A |
| `fig18`, `fig20b` | Study 2B |
| `fig19`, `fig19b` | run-up to filter infeasibility (circle and square crossing) |
| `fig21` | required bound per nominal |
| `fig22` | crowd-size sweep |
| `fig23` | scenario transfer |
| `fig24` | Study 3B |
| `fig25` | required-bound prediction |
| `fig26` | early training |

## Reproducing

Run the notebook from the top on Kaggle (CPU, internet on). With the same seeds and software versions
it regenerates every file in this folder. Set `QUICK_TEST = True` first for a short end-to-end check;
its output goes to a separate folder and is not comparable to these results.
