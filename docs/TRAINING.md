# Training and replay

The [case study](CASE_STUDY.md) describes the trials, model changes, and results. The [allocation notebook](notebooks/learned_allocation.ipynb) walks through the partitioning class and the training loss. The [replay notebook](reproduce_figure3.ipynb) regenerates the comparison figure from the saved weights. This guide gives the commands for replay and refitting.

## Install

From the repository root, use Python 3.12:

    python -m pip install -c docs/manuscript-constraints.txt -e . matplotlib

The package pins the diffWOFOST source revision in [pyproject.toml](../pyproject.toml). The tested replay uses PCSE 6.1.1. Training uses CPU processes with the Linux fork start method; run refits on Linux or in Colab. See the [data and weights licence](../DATA_LICENSE.md).

## Replay the saved models

    python -m hybrid_potato.replay_figure3 --root . --output results/manuscript_replay

This uses the two-output checkpoint in results/manuscript/roots_and_tubers.pt and the three ordinary LSTM checkpoints in results/lstm_runs/. It generates the vector figure, treatment-date predictions (2020_matched.csv), stratified error and bias scores (2020_errors_by_stratum_and_seed.csv), and harvest contrasts (2020_harvest_n2_minus_n0.csv).

## Refit the leaf-and-stem allocation network

    python -m hybrid_potato.train_shoot_allocation --root . \
      --output results/manuscript_replay/refit_leaf_checkpoint \
      --initialization leaf-checkpoint --seed 13 --evaluations 20 --workers 2

One network is fitted across all 2019 trajectories by differentiating through the daily simulations. All WOFOST parameters are fixed. The objective uses available LAI, leaf dry matter and stem dry matter observations up to and including the observed N2 LAI peak for each site–cultivar–irrigation group.

For each variable in each site–cultivar group, the loss adds two terms: the mean squared standardized residual and the squared mean error in the paired N2–N0 contrast. The contrast is computed on shared sampling dates, separately by irrigation level, then averaged across the two levels. Residual scales are 1.0 m²/m² for LAI, 0.4 t/ha for leaf dry matter, and 0.5 t/ha for stem dry matter. The three variables and six site–cultivar groups have equal weight. Missing measurements are masked. The optimizer is L-BFGS-B with bounds of ±7 on the weights and a squared distance penalty of 0.00005 toward initialization.

**Initialization.** The default starts from the earlier leaf-only checkpoint in results/anchored_refit/allocation_weights.pt. It copies the hidden layer and leaf readout and initializes the stem readout to 15% of the leaf readout. To start independently, use the random initialization flag with a seed and a different output directory.

This refit optimizes the retained leaf-and-stem model on its own. The original experiment optimized two candidate allocation rules together, which can alter the optimizer's steps. To reproduce the reported numbers, use the saved final checkpoint. The refit command writes refit_weights.pt and refit_trace.csv to its output directory.

To evaluate a new fit on 2020:

    python -m hybrid_potato.replay_figure3 --root . \
      --weights results/manuscript_replay/refit_leaf_checkpoint/refit_weights.pt \
      --output results/manuscript_replay/refit_leaf_checkpoint/evaluation

## Train the LSTM reference

    python -m hybrid_potato.lstm --inputs data \
      --output results/manuscript_replay/lstm_refit

The LSTM reads daily weather, time since planting, thermal time, daily and cumulative fertilizer and irrigation, and site, soil and cultivar descriptors. It predicts six crop variables through a shared recurrent layer and a softplus output. Its training loss combines scaled observed-state errors and paired N2–N0 contrast errors, including tuber dry matter. Input normalization and loss scales are estimated on the fitting subset.

Within 2019, the script holds aside Lelystad Innovator and Vredepeel Festien for validation. It compares 8, 16, and 32 recurrent units across seeds 13, 37, and 61. The optimizer is AdamW (learning rate 0.006, weight decay 0.003, gradient norm clipped at 1). Candidate fits use up to 240 epochs, with stopping after 35 epochs without a validation improvement of at least 0.0001. The ordinary LSTM selected for this comparison has 32 units and is refitted for 64 epochs on all 2019 data. The command also fits the exploratory constrained LSTM; the case study uses only the ordinary LSTM. Its scores, settings, and newly fitted checkpoints go to the requested directory. The default case-study replay continues to use the original LSTM checkpoints.
