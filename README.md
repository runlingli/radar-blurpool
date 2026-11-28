# Radar BlurPool

We're training an image classifier on simulated radar (SAR) pictures and testing it on real ones. Models trained this way do a lot worse on real pictures, and that drop is what we're studying. Our idea is that the model latches onto fine grain the simulator gets wrong. If that's true, blurring a little before each downsampling step should help. That's called anti-aliasing, and BlurPool is the layer that does it.

## How to run

Open the numbered notebooks in Google Colab and select a GPU runtime. The pilot downloads SAMPLE and sets the data path automatically.

## Notebooks

| Notebook | Owner | Status |
| --- | --- | --- |
| `01-epoch-pilot.ipynb` | Person 1 | Runnable pilot: choose EPOCHS |
| `02-baseline.ipynb` | Person 1 | Planned |

Use a number and topic, for example `02-baseline.ipynb`. Each notebook has one owner. Put reusable code in `src/`.

Under `results/`, use `runs-baseline.csv`, `runs-grid.csv`, or `runs-filter.csv`. Save report plots as PNGs with `savefig` under `results/figures/`. After a Colab run, download the results CSV and commit it locally.
