# Radar BlurPool

We're training an image classifier on simulated radar (SAR) pictures and testing it on real ones. Models trained this way do a lot worse on real pictures, and that drop is what we're studying. Our idea is that the model latches onto fine grain the simulator gets wrong. If that's true, blurring a little before each downsampling step should help. That's called anti-aliasing, and BlurPool is the layer that does it.

## How to run

Open the numbered notebooks in Google Colab and select a GPU runtime. The pilot downloads SAMPLE and sets the data path automatically.

## Notebooks

| Notebook | Owner | Status |
| --- | --- | --- |
| `01-epoch-pilot.ipynb` | Person 1 | Runnable pilot: choose EPOCHS |
| `02-baseline.ipynb` | Person 1 | Done |
| `03-model-variants.ipynb` | Person 2 | Ready to run: 25-run grid |
| `04-frequency-analysis.ipynb` | Person 3 | Complete: frequency analysis, filter sensitivity, and confusion matrices |

## Models

`make_model` takes `plain`, `blurpool` or `blurinput`. All three have the same trainable parameters. `blurpool` anti-aliases every stride-2 step in ResNet-18. `blurinput` blurs its own input with the same filter before the plain network, so evaluate it on the same images as the other two. `train(..., augment=True)` adds random shifts of up to 8 pixels and Gaussian noise (std 0.05) to each training batch. `src/checks.py` has the stripe test and other sanity checks.

Use a number and topic, for example `02-baseline.ipynb`. Each notebook has one owner. Put reusable code in `src/`.

Under `results/`, use `runs-baseline.csv`, `runs-grid.csv`, or `runs-filter.csv`. Save report plots as PNGs with `savefig` under `results/figures/`. After a Colab run, download the results CSV and commit it locally.

## Person 3 notebook

`04-frequency-analysis.ipynb` includes the executed tables and all four analysis
figures. To run it locally, install `requirements.txt` and open it from the repo
or `notebooks/` folder. Put SAMPLE decibel images under
`data/SAMPLE_dataset_public/png_images/decibel/` and extract the checkpoint
archive under `checkpoints/ECS174_radar_runs/`. Edit the two paths in the first
cell if your files are elsewhere. In Colab, clone the repo and set `repo_dir`
to that checkout before using the data paths appropriate to your runtime.

The main experiment uses the three unaugmented models, five seeds, and seven
input versions on real 17° data (105 evaluations). `results/runs-filter.csv`
contains fractional accuracies. `results/filter-summary.csv` uses percentages
and percentage-point changes. Prediction caches are local and ignored by Git.
Missing caches are recomputed. Set `resume = False` to start a fresh run, such
as after changing the environment. No cells train models or write to Drive.
