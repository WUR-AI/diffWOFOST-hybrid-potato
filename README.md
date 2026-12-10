# diffWOFOST hybrid potato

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
| `hybrid_potato/` | Trial loader, crop component, trainer, and the canopy LSTMs |
| `data/` | Corrected fertiliser schedules and the published trial inputs |
| `results/` | 2019 fits scored on 2020 |
| `notebooks/nitrogen_response.ipynb` | The 2020 comparison |
| `notebooks/process_learning.ipynb` | Earlier working notes; paths in that notebook refer to the old layout |

`results/diff_author` is the published Berghuijs run. `results/diff_alternative`
is the one-parameter decay. `results/diff_direct_alternative` is the monotone
network. `results/diff_free_alternative` is the free stress network.
`results/lstm_constraint_comparison` is the constrained canopy LSTM.

## Run

```bash
pip install -e .
python -m hybrid_potato.allocation --inputs data --output results/allocation_refit
```

Refitting uses 2019 and scores 2020. The saved runs are already in `results/`.

Retraining the season LSTM also needs the daily Herman reference at
`data/pcse610-herman-corrected/daily.csv`. That export is not in this repository.

## Licence

Code is EUPL-1.1, the same licence as diffWOFOST. Trial data and trained weights
are CC BY-NC-SA 4.0. See `DATA_LICENSE.md`.
