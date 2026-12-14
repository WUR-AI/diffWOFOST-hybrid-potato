# diffWOFOST hybrid potato

A process-learning case study using the ten Den potato trials. A neural network embedded in WOFOST 8.1/SNOMIN learns how simulated nitrogen stress changes biomass allocation to leaves and stems.

- **[Notebook: the allocation override](docs/notebooks/learned_allocation.ipynb)** — how the network replaces WOFOST partitioning, how that rule is trained, and what the published weights do. [Open in Colab](https://colab.research.google.com/github/WUR-AI/diffWOFOST-hybrid-potato/blob/3e96bf36b6d1b6c222849be88195d966dde7dd4e/docs/notebooks/learned_allocation.ipynb).
- **[Case study and results](docs/CASE_STUDY.md)** — trials, model comparison, figures, and results in one guide.
- **[Training and replay](docs/TRAINING.md)** — environment, commands, model settings, and how to refit.
- **[Seasonal plots (PDF)](docs/tenden_nitrogen_process_learning_crop_variables.pdf)** — daily crop trajectories for all site–cultivar combinations in 2019 and 2020.

The inputs live in data/ and the analysis code in hybrid_potato/. Earlier leaf-only checkpoints in results/ are kept for provenance and initialization.

## Licence

The code uses EUPL-1.1, the same licence as [diffWOFOST](https://github.com/WUR-AI/diffWOFOST). See [DATA_LICENSE.md](DATA_LICENSE.md) for field data, model inputs, and checkpoints.
