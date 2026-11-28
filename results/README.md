# Results

Copy here the `results/` folder that a full notebook run writes (on Kaggle: `/kaggle/working/results`),
one subfolder per notebook version:

```
results/
└── v7_1/
    ├── tables/                        # every table*.csv / .tex the paper cites
    ├── figures/                       # every fig*.png / .pdf
    ├── reproducibility_manifest.json  # seeds, configs, run IDs, software versions
    ├── project_config.json
    └── MANIFEST.csv                   # list of all result files the run produced
```

Do **not** commit `runs/` (trained models, checkpoints, VecNormalize statistics, TensorBoard logs)
or `onnx/`; `.gitignore` already excludes them. Archive the trained models separately (for example
as a Kaggle dataset or on Zenodo) and link them here.

Every number in the papers should be traceable to a file in this folder.
