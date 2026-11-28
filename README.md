# Residual RL with a CBF Safety Filter for Crowd Navigation

Code, experiments and results for

> D. A. Tazwar, A. Biswas, S. R. Sohan, "Control Barrier Function Safety Filtering for Residual and
> End-to-End Reinforcement Learning in Crowd Navigation," *29th International Conference on Computer
> and Information Technology (ICCIT)*, Cox's Bazar, Bangladesh, Dec. 2026. Accepted, to appear.

and its journal extension (in progress).

A holonomic robot crosses a crowd of ORCA-driven pedestrians who do not react to it. Every
architecture is built from up to three layers:

| Layer | Role | Module |
|---|---|---|
| 1. Nominal controller | goal-seeking (`L1`) or ORCA for the robot (`O1`) | `nominal.py`, `orca.py` |
| 2. Residual RL policy | PPO correction added to the nominal, bounded by the residual limit *r* | `control.py`, `rl_utils2.py` |
| 3. CBF safety filter | minimum-intervention CBF-QP: the closest command to the proposal that keeps every barrier *h<sub>i</sub>* ≥ 0 | `cbf.py`, `fast_cbf.py` |

**Research question.** Under a minimal-intervention CBF safety filter, when does a bounded residual
policy keep the closed loop out of states where the filter becomes infeasible, and how must the bound
be chosen relative to the nominal controller?

**Main findings of the conference paper.** The filter is worth 43.0 percentage points of success to the
residual architecture but 5.0 to the end-to-end one, where it mainly lowers collisions (5.2% → 0.2%).
Raising the residual bound from 0.5 to 1.2 lifts hard-difficulty success from 47.8% to 98.9% with
nothing else changed.

## Architectures

| Mode | Nominal | RL | CBF filter |
|---|---|---|---|
| `L1` | goal-seeking | – | – |
| `L1_CBF` | goal-seeking | – | ✓ |
| `L1_RL` | goal-seeking | residual | – |
| `L1_RL_CBF` | goal-seeking | residual | ✓ |
| `L2` | – | end-to-end | – |
| `L2_CBF` | – | end-to-end | ✓ |
| `O1` | ORCA | – | – |
| `O1_CBF` | ORCA | – | ✓ |
| `O1_RL_CBF` | ORCA | residual | ✓ |

## Repository layout

```
├── notebooks/
│   └── CBFRL_Nav_7_1.ipynb      # the experiment notebook (source of truth, with outputs)
├── src/                         # modules written by the notebook's %%writefile cells
│   ├── orca.py                  # pure-Python ORCA (pedestrians and the O1 nominal)
│   ├── nominal.py               # layer 1: goal-seeking and ORCA nominal controllers
│   ├── cbf.py, fast_cbf.py      # layer 3: CBF-QP safety filter and exact closed-form solver
│   ├── control.py               # layer 2 and the architecture dispatcher (all modes)
│   ├── crowd_env2.py            # Gymnasium environment: MDP, reward, scenarios, metrics
│   ├── curriculum.py            # three-stage difficulty curriculum
│   ├── config.py                # all configuration and run tags
│   ├── rl_utils2.py             # PPO training, checkpoint selection, evaluation, statistics
│   ├── state_analysis.py        # feasibility margin and required-bound analysis
│   ├── baselines.py, trace.py   # classical baselines, single-episode recorder
│   ├── tables.py, figures.py    # results tables and paper figures
│   └── ros2_deployment_node.py  # ROS 2 deployment sketch (not run in training/eval)
├── tests/
│   ├── conftest.py
│   └── test_validation.py       # 29 validation tests (CBF, controllers, env, run tags, ...)
├── scripts/
│   └── sync_src_from_notebook.py
├── results/                     # tables, figures and manifests produced by the notebook
├── paper/                       # LaTeX source of the papers
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Installation

Python 3.12 was used for all reported results.

```bash
git clone https://github.com/DAhnaf/cbf-residual-rl-crowd-nav.git
cd cbf-residual-rl-crowd-nav
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the validation suite (no training needed):

```bash
pytest tests -q
```

Run the full experiment: open `notebooks/CBFRL_Nav_7_1.ipynb` on Kaggle (CPU, internet on) or locally
and run all cells. Set `QUICK_TEST = True` first to check that the pipeline completes end to end
with a few thousand training steps per run; its results go to a separate `results_quicktest/` folder and are not real numbers.
The full v7.1 session took about 10 hours on a 4-core Kaggle CPU, reusing finished runs from earlier
sessions where their evaluation reproduced exactly.

## Working on the code

The notebook is the single source of truth. Edit a module in its `%%writefile` cell, then regenerate
`src/` and `tests/`:

```bash
python scripts/sync_src_from_notebook.py notebooks/CBFRL_Nav_7_1.ipynb
pytest tests -q
```

`--check` reports any file that has drifted from the notebook without changing it.

## Reproducibility

Every run is seeded (`config.ProjectConfig.global_seed`, three training seeds, 120 held-out test
scenarios per difficulty, disjoint from training and checkpoint selection). The notebook writes
`results/reproducibility_manifest.json` (seeds, configurations, run IDs, software versions),
`project_config.json` and `MANIFEST.csv` (every result file on disk). Trained models are not stored
in this repository because of their size.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`). The paper has been accepted at
ICCIT 2026 and is not yet published; this entry will be updated with the DOI and pages once it
appears in IEEE Xplore.

```bibtex
@inproceedings{tazwar2026cbf,
  author    = {Tazwar, Dewan Ahnaf and Biswas, Anik and Sohan, Shohanur Rahman},
  title     = {Control Barrier Function Safety Filtering for Residual and End-to-End
               Reinforcement Learning in Crowd Navigation},
  booktitle = {29th International Conference on Computer and Information Technology (ICCIT)},
  address   = {Cox's Bazar, Bangladesh},
  year      = {2026},
  note      = {Accepted, to appear}
}
```

## Related work from the same codebase

A. Biswas, D. A. Tazwar, M. Wahiduzzaman, "An Ablation Study of Reward Shaping Components in Deep
Reinforcement Learning for Socially Aware Robot Navigation," ICCIT 2026 (accepted, to appear).

## License

MIT. See [LICENSE](LICENSE).

## Contact

Dewan Ahnaf Tazwar, Department of Robotics and Mechatronics Engineering, Daffodil International
University, Dhaka, Bangladesh. tazahnf@gmail.com
