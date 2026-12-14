"""Fit one leaf-and-stem allocation network on the 2019 potato trials.

WOFOST parameters stay fixed. For LAI, leaf dry matter and stem dry matter,
through each group's observed N2 canopy peak, the loss adds the mean squared
standardized residual to the squared error of the paired N2–N0 contrast.
Scales are 1.0 m²/m², 0.4 t/ha and 0.5 t/ha. Site–cultivar groups have equal
weight. L-BFGS-B keeps every weight inside ±7 and penalizes squared distance
from the start by 0.00005. Tuber yield is not in the loss.

    python -m hybrid_potato.train_shoot_allocation --root . \\
        --output results/manuscript_replay/refit

The reported scores use results/manuscript/roots_and_tubers.pt. A new fit
writes refit_weights.pt and refit_trace.csv. Training uses forked CPU workers,
so run it on Linux or in Colab.
"""
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from multiprocessing import get_context
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from . import experiment, lstm
from .manuscript import (
    TUBER_TARGET, UPTAKE_CEILING, ShootAllocationNetwork, observation_windows, partitioning_component,
)
from .probe import setup_backend

TARGETS = {"WLV": .4, "LAI": 1., "WST": .5}
REGULARIZATION = .00005
simulation = partitioning = training_groups = None


def initialize_network(root, seed):
    torch.manual_seed(seed)
    network = ShootAllocationNetwork()
    from .allocation import LeafAllocationMLP

    reference = LeafAllocationMLP()
    reference.load_state_dict(torch.load(
        root / "results/anchored_refit/allocation_weights.pt", weights_only=True))
    with torch.no_grad():
        network.hidden.load_state_dict(reference.hidden.state_dict())
        network.head.weight[0].copy_(reference.out.weight[0])
        network.head.weight[1].copy_(.15 * reference.out.weight[0])
    return network


def loss(frame, predictions):
    terms = []
    for variable, scale in TARGETS.items():
        valid = frame[variable].notna().to_numpy(copy=True)
        observed = torch.as_tensor(frame.loc[valid, variable].to_numpy(copy=True), dtype=torch.float64)
        residual = (predictions[variable][valid] - observed) / scale
        pairing = frame.loc[valid, ["irrigation", "date", "nitrogen"]].copy()
        pairing["index"] = np.arange(len(residual))
        paired = pairing.pivot(index=["irrigation", "date"], columns="nitrogen", values="index")
        paired = paired.dropna(subset=["N0", "N2"])
        contrast = [(residual[rows.N2.to_numpy(dtype=int, copy=True)] -
                     residual[rows.N0.to_numpy(dtype=int, copy=True)]).mean().square()
                    for _, rows in paired.groupby(level="irrigation")]
        terms.append(residual.square().mean() + torch.stack(contrast).mean())
    return torch.stack(terms).mean()


def train_case(task):
    key, vector = task
    frame = training_groups[key]
    model = ShootAllocationNetwork()
    model.stress_log = None
    vector_to_parameters(torch.tensor(vector, dtype=torch.float64), model.parameters())
    cases = sorted(case for case in experiment.TRIALS if case[:3] == key)
    slots = {case[-1]: i for i, case in enumerate(cases)}
    output = simulation(cases[0], batch=cases, tuber_target=TUBER_TARGET,
                        uptake_ceiling=UPTAKE_CEILING, until=frame.date.max().date(),
                        nn_model=model, partitioning_class=partitioning)
    predictions = {
        variable: torch.stack([output[row.date.date()][variable][slots[row.treatment]]
                               for row in frame.itertuples(index=False)])
        / (1. if variable == "LAI" else 1000.) for variable in TARGETS
    }
    value = loss(frame, predictions)
    gradients = torch.autograd.grad(value, tuple(model.parameters()))
    return float(value.detach()), parameters_to_vector(gradients).detach().numpy()


def refit(root, output, seed, evaluations, workers):
    global simulation, partitioning, training_groups
    torch.set_num_threads(1)
    experiment.VARIABLES = list(TARGETS)
    raw = experiment.initialize(root / "data", irrigations=("W1", "W2"), uptake_ceiling=None)
    frame = observation_windows(raw)
    frame = frame.loc[frame.year.eq(2019) & frame.date.le(frame.peak)].copy()
    for variable in ("WLV", "WST"):
        frame[variable] /= 1000.
    training_groups = dict(tuple(frame.groupby(["site", "year", "cultivar"])))
    simulation, partitioning = setup_backend(), partitioning_component()
    model = initialize_network(root, seed)
    start = parameters_to_vector(model.parameters()).detach().numpy().copy()
    output.mkdir(parents=True, exist_ok=True)
    trace = []
    best = np.inf

    with get_context("fork").Pool(workers) as pool:
        def objective(vector):
            nonlocal best
            fits = pool.map(train_case, [(key, vector) for key in training_groups])
            level, gradient = zip(*fits)
            change = vector - start
            value = float(np.mean(level)) + REGULARIZATION * np.square(change).sum()
            derivative = np.mean(gradient, axis=0) + 2. * REGULARIZATION * change
            if not np.isfinite(value) or not np.isfinite(derivative).all():
                raise FloatingPointError("Non-finite training loss or gradient")
            trace.append(dict(step=len(trace)+1, loss=value, seed=seed))
            pd.DataFrame(trace).to_csv(output / "refit_trace.csv", index=False)
            print(f"Evaluation {len(trace)}: loss = {value:.5f}", flush=True)
            if value < best:
                best = value
                vector_to_parameters(torch.from_numpy(vector.copy()), model.parameters())
                torch.save(model.state_dict(), output / "refit_weights.pt")
            return value, derivative

        result = minimize(objective, start, jac=True, method="L-BFGS-B",
                          bounds=[(-7., 7.)]*len(start),
                          options={"maxfun": evaluations, "maxiter": evaluations,
                                   "maxls": 6, "ftol": 1.e-5, "gtol": 1.e-4})
    print(result.message, flush=True)


def main():
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--evaluations", type=int, default=20)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.evaluations < 1 or args.workers < 1:
        parser.error("--evaluations and --workers must be positive")
    expand = os.path.expanduser
    with tempfile.TemporaryDirectory(prefix="tenden-refit-") as home:
        with patch("os.path.expanduser", side_effect=lambda path: home if path == "~" else expand(path)):
            refit(args.root, args.output, args.seed, args.evaluations, args.workers)


if __name__ == "__main__":
    main()
