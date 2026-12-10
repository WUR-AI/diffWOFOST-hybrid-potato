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
| `hybrid_potato/` | Trial loader, leaf-allocation component, and the six-output LSTM |
| `data/` | Corrected fertiliser schedules and the published trial inputs |
| `results/` | 2019 fits scored on 2020 |
| `docs/tenden_nitrogen_process_learning_crop_variables.pdf` | 2020 comparison for the five models below |

The report compares five models.

1. Berghuijs rerun. Published crop and soil inputs, with the corrected fertiliser schedule.
2. Berghuijs plus uptake and tuber target. Maximum nitrogen uptake is 7.2 kg N/ha/day and the tuber nitrogen target is 1.4% of dry matter.
3. The same uptake and tuber settings, with `LeafAllocationMLP` changing the leaf share.
4. An LSTM for six crop variables.
5. The same LSTM with one growth phase and one decline phase for leaf area and leaf mass.

Saved weights for model 3 are in `results/diff_free_alternative`. Models 1 and 2 have no learned weights. Saved weights for models 4 and 5 are in `results/lstm_runs`.

Model 3 in the report is that saved network divided by its value at zero stress, so the multiplier starts at 1. The checkpoint itself is about 0.886 there. Training writes the raw response. Replay writes the report response.

PCSE must be exactly 6.1.0. Both workflows reject any other version.

## Run

```bash
pip install -e .
python -m hybrid_potato.allocation --inputs data --output results/allocation_refit
python -m hybrid_potato.allocation --replay results/diff_free_alternative/allocation_weights.pt --output results/diff_free_anchored
python -m hybrid_potato.lstm --inputs data --output results/lstm_runs
```

Refitting uses 2019 and scores 2020 with the raw multiplier. The replay command scores the same weights on 2020 after dividing by the zero-stress multiplier. The saved runs are already in `results/`.

## Licence

Code is EUPL-1.1, the same licence as diffWOFOST. Trial data and trained weights
are CC BY-NC-SA 4.0. See `DATA_LICENSE.md`.
