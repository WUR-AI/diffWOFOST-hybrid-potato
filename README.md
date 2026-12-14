# diffWOFOST hybrid potato

## Manuscript reproduction

Start with [the Figure 3 notebook](docs/reproduce_figure3.ipynb). It reruns the
two-output leaf and stem allocation fit, the corresponding WOFOST baseline,
and the ordinary LSTM from the saved model weights. It regenerates the data
panels of Figure 3 and exports overall and stratified errors and biases.

In Google Colab, open the notebook from this repository and select **Run all**.
The setup cell fetches the repository and installs the pinned dependencies into
an isolated environment. The notebook writes the vector figure and CSV files
to results/manuscript_replay; download these before closing the session.

The [crop-variable report](docs/tenden_nitrogen_process_learning_crop_variables.pdf)
shows daily trajectories for the two WOFOST configurations in both trial years,
with the LSTM included in the score summaries. The notebook also offers an
optional refit of the two-output allocation network, initialized either from
the earlier leaf checkpoint or from a new seed.

The commands below for the leaf-only fit describe an earlier experiment.

A leaf-allocation study on the Ten Den potato trials. A small network sits inside
WOFOST 8.1/SNOMIN and changes the leaf share as a function of shoot nitrogen
stress. The crop model is [diffWOFOST](https://github.com/WUR-AI/diffWOFOST)
on the `pcse-6.1` branch. This repository is the study, not the model library.

The network is `LeafAllocationMLP`. The crop component is `LeafAllocation`.
The engine receives that pair through `CROP_COMPONENTS`, the same way the other
hybrid models receive a network.

## Layout

| Path | Contents |
| --- | --- |
| `hybrid_potato/` | Trial loader, leaf-allocation component, and the six-output LSTM |
| `data/` | Corrected fertiliser schedules and the published trial inputs |
| `results/` | 2019 fits scored on 2020 |
| `docs/tenden_nitrogen_process_learning_crop_variables.pdf` | Final leaf-and-stem allocation and LSTM comparison, with 2019 and 2020 trajectories |

The earlier leaf-only experiment compared five models.

1. Berghuijs rerun. Published crop and soil inputs, with the corrected fertiliser schedule.
2. Berghuijs plus uptake and tuber target. Maximum nitrogen uptake is 7.2 kg N/ha/day and the tuber nitrogen target is 1.4% of dry matter.
3. The same uptake and tuber settings, with `LeafAllocationMLP` changing the leaf share.
4. An LSTM for six crop variables.
5. The same LSTM with one growth phase and one decline phase for leaf area and leaf mass.

Saved weights and scores for model 3 are in `results/anchored_refit`. Models 1 and 2 have no learned weights. Saved weights for models 4 and 5 are in `results/lstm_runs`.

That leaf-only fit uses a multiplier of 1 at zero nitrogen stress and enforces this during training and evaluation. It starts from the earlier allocation fit in `results/diff_free_alternative` and uses only 2019 observations during refitting.

The manuscript environment uses PCSE 6.1.1 with the pinned diffWOFOST revision. The earlier experiments used PCSE 6.1.0.

## Run

```bash
pip install -e .
python -m hybrid_potato.allocation --inputs data --output results/allocation_refit
python -m hybrid_potato.allocation --replay results/anchored_refit/allocation_weights.pt --output results/anchored_replay
python -m hybrid_potato.lstm --inputs data --output results/lstm_runs
```

Refitting uses 2019 and scores 2020. The replay command reproduces the report model from its saved weights. The refit and replay write to separate output directories.

## Licence

Code is EUPL-1.1, the same licence as diffWOFOST. Trial data and trained weights
are CC BY-NC-SA 4.0. See `DATA_LICENSE.md`.
