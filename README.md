# diffWOFOST hybrid potato

A process-learning case study using the ten Den potato trials. A neural network embedded in WOFOST 8.1/SNOMIN learns how simulated nitrogen stress changes biomass allocation to leaves and stems.

- **[Case study and results](docs/CASE_STUDY.md)** — trials, model comparison, figures, and results in one guide.
- **[Training and replay](docs/TRAINING.md)** — environment, commands, model settings, and how to refit.
- **[Colab notebook](https://colab.research.google.com/github/WUR-AI/diffWOFOST-hybrid-potato/blob/6e4957eacad8b79ed727c0176e176b832424e4c2/docs/reproduce_figure3.ipynb)** — reproduce the plots and export scores from the archived fits. The [notebook source](docs/reproduce_figure3.ipynb) can also be opened locally.
- **[Seasonal plots (PDF)](docs/tenden_nitrogen_process_learning_crop_variables.pdf)** — daily crop trajectories for all site–cultivar combinations in 2019 and 2020.

The inputs live in data/ and the analysis code in hybrid_potato/. Earlier leaf-only checkpoints in results/ are kept for provenance and initialization.

## Licence

The code uses EUPL-1.1, the same licence as [diffWOFOST](https://github.com/WUR-AI/diffWOFOST). See [DATA_LICENSE.md](DATA_LICENSE.md) for field data, model inputs, and checkpoints.
