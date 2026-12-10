"""Fit allocation responses by backpropagating through diffWOFOST 8.1/SNOMIN."""
from argparse import ArgumentParser
import gc
import json
from math import expm1, log
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
from torch import nn
from torch.nn.functional import softplus
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from .paths import RESULTS as HERE
from .probe import setup_backend, trial
from .residuals import CanopyResiduals

MODEL_NAMES = ("DVS_MLP", "N_scalar", "N_MLP")
PARTITION_CLASS = None


class AllocationMLP(nn.Module):
    """Predict the logit of the allocation response strength from development stage."""

    def __init__(self, initial_strength):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(1, 2), nn.Tanh(), nn.Linear(2, 1)).double()
        with torch.no_grad():
            self.layers[0].weight.copy_(torch.tensor([[.85], [-.65]], dtype=torch.float64))
            self.layers[0].bias.copy_(torch.tensor([.12, -.19], dtype=torch.float64))
            self.layers[2].weight.copy_(torch.tensor([[.065, -.071]], dtype=torch.float64))
            self.layers[2].bias.fill_(log(expm1(initial_strength)))

    def forward(self, exposure, dvs):
        stage = dvs.clamp(0, 2).unsqueeze(-1) - .5
        strength = softplus(self.layers(stage).squeeze(-1))
        return torch.exp(-exposure * strength)


class AllocationModels(nn.Module):
    names = MODEL_NAMES
    unpenalized = (0, 7, 14)

    def __init__(self):
        super().__init__()
        self.scalar = nn.Parameter(torch.tensor(1., dtype=torch.float64))
        self.stage = AllocationMLP(.2)
        self.nitrogen = AllocationMLP(1.)

    def multiplier(self, stress, dvs, members, with_stock):
        stacked = [
            self.stage(torch.ones_like(stress[:members]), dvs[:members]),
            torch.exp(-self.scalar * stress[members:2 * members]),
            self.nitrogen(stress[2 * members:3 * members], dvs[2 * members:3 * members]),
        ]
        if with_stock:
            stacked.append(torch.ones_like(stress[3 * members:]))
        return torch.cat(stacked)


class DirectNitrogenMLP(nn.Module):
    """Learn a bounded monotone leaf-allocation factor directly from N stress."""

    names = ("N_direct_MLP",)
    unpenalized = ()

    def __init__(self):
        super().__init__()
        self.slopes = nn.Parameter(torch.tensor([.15, .55, .25], dtype=torch.float64))
        self.hidden_biases = nn.Parameter(torch.tensor([-.15, -.5, -.8], dtype=torch.float64))
        self.outputs = nn.Parameter(torch.tensor([1.2, 1.4, 1.3], dtype=torch.float64))

    def forward(self, stress):
        baseline = torch.tanh(self.hidden_biases)
        response = torch.tanh(stress.unsqueeze(-1) * softplus(self.slopes) + self.hidden_biases)
        decrease = ((response - baseline) * softplus(self.outputs)).sum(dim=-1)
        return 2. * torch.sigmoid(-decrease)

    def multiplier(self, stress, dvs, members, with_stock):
        output = self(stress[:members])
        return torch.cat((output, torch.ones_like(stress[members:]))) if with_stock else output


class WeakStartDirectNitrogenMLP(DirectNitrogenMLP):
    def __init__(self):
        super().__init__()
        with torch.no_grad():
            self.outputs.copy_(torch.tensor([-.4, -.2, 0.], dtype=torch.float64))


class FreeStressMLP(nn.Module):
    """Leaf-share multiplier as a free function of nitrogen stress.

    Eight tanh units, then an exponential so the factor stays positive.
    The exponential is clipped to about 0.03–1.8 so a trial step cannot
    hand the crop a negative stem fraction. Nothing in the network forces
    the curve to start at 1 or to fall as stress rises.
    """

    names = ("N_free",)
    unpenalized = ()

    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(1, 8).double()
        self.out = nn.Linear(8, 1).double()
        with torch.no_grad():
            self.hidden.weight.normal_(0., .3)
            self.hidden.bias.zero_()
            self.out.weight.zero_()
            self.out.bias.zero_()

    def forward(self, stress):
        hidden = torch.tanh(self.hidden(stress.unsqueeze(-1)))
        raw = self.out(hidden).squeeze(-1)
        return torch.exp(raw.clamp(-3.5, .6))

    def multiplier(self, stress, dvs, members, with_stock):
        output = self(stress[:members])
        return torch.cat((output, torch.ones_like(stress[members:]))) if with_stock else output


def group_predictions(design, model=None, *, phase):
    keys = design.keys
    with_stock = phase == "test"
    names = ("stock",) if model is None else model.names + (("stock",) if with_stock else ())
    batch = keys * len(names)
    columns = trial.VARIABLES if with_stock else trial.VARIABLES[:2]
    frame = design.frame
    matrix = {}
    cutoff = None if with_stock else frame.date[design.through_peak].max().date()
    if model is not None and PARTITION_CLASS is not None:
        output = BACKEND(
            keys[0], batch=batch, tuber_target=TUBER_TARGET, until=cutoff,
            canopy_only=not with_stock, nn_model=model.for_simulation(len(keys), with_stock),
            partitioning_class=PARTITION_CLASS,
        )
    else:
        gate = None if model is None else lambda stress, dvs: model.multiplier(stress, dvs, len(keys), with_stock)
        output = BACKEND(keys[0], gate, batch=batch, tuber_target=TUBER_TARGET,
                         until=cutoff, canopy_only=not with_stock)
    for k, name in enumerate(names):
        rows = [None] * len(frame)
        for j, key in enumerate(keys):
            slot = k * len(keys) + j
            for index in design.index[key]:
                day = frame.date.iat[index].date()
                values = output.get(day, {})
                row = [values.get(var) for var in columns]
                if all(value is not None for value in row):
                    rows[index] = torch.stack([value[slot] / scale for value, scale in
                                               zip(row, trial.SCALE[:len(columns)])])
                else:
                    rows[index] = torch.full((len(columns),), torch.nan, dtype=torch.float64)
        matrix[name] = torch.stack(rows)
    return matrix


def errors_for_group(design, prediction, scales):
    error = prediction[:, :2] - torch.as_tensor(design.observed[:, :2])
    loss = error.new_zeros(())
    for i in range(2):
        valid = design.through_peak & np.isfinite(design.observed[:, i])
        paired = valid[design.n0] & valid[design.n2]
        n0, n2 = design.n0[paired], design.n2[paired]
        # Here a block is one site–cultivar group. Average dates within each irrigation pair.
        irrigation = design.frame.irrigation.to_numpy()[n2]
        differences = error[n2, i] - error[n0, i]
        mean_gap = torch.stack([differences[irrigation == level].mean()
                                for level in sorted(set(irrigation))])
        loss = loss + (error[valid, i] / (2 * scales[2 * i])).square().sum()
        loss = loss + (mean_gap / (2 * scales[2 * i + 1])).square().sum()
    return loss


def group_worker(task):
    key, phase, weights, scales = task
    design = DESIGNS[key]
    model = None
    if weights is not None:
        model = MODEL_CLASS()
        vector_to_parameters(torch.tensor(weights, dtype=torch.float64), model.parameters())
    if phase == "fit":
        try:
            outputs = group_predictions(design, model, phase=phase)
            terms = torch.stack([errors_for_group(design, outputs[name], scales) for name in model.names])
            grad = torch.autograd.grad(terms.sum(), tuple(model.parameters()))
            result = terms.detach().numpy(), parameters_to_vector(grad).detach().numpy()
        except Exception as err:
            print(f"rejected {key}: {type(err).__name__}: {err}", flush=True)
            result = np.full(1, 1.e3), np.asarray(weights, dtype=float)
    else:
        with torch.no_grad():
            predictions = group_predictions(design, model, phase=phase)
            result = {name: values.numpy() for name, values in predictions.items()}
    gc.collect()
    return key, result


def group_ids(design, blocks):
    ids = {(*row[:3], row[3], row[4]): i for i, row in enumerate(
        design.frame[trial.KEY + ["date"]].itertuples(index=False, name=None))}
    return {key: np.array([ids[row] for row in DESIGNS[key].frame[trial.KEY + ["date"]].itertuples(
        index=False, name=None)]) for key in blocks}


def run(folder, background, workers, max_fun, direct=False, weak_start=False, resume_weights=None,
        free_stress=False, allocation_network=None, partitioning_component=None, output_dir=None):
    global DESIGNS, BACKEND, TUBER_TARGET, MODEL_CLASS, PARTITION_CLASS
    start = perf_counter()
    TUBER_TARGET = None if background == "author" else .014
    trial.VARIABLES = [*trial.VARIABLES, "WST"]
    trial.SCALE = np.r_[trial.SCALE, 1000.]
    data = trial.initialize(folder, irrigations=("W1", "W2"),
                            uptake_ceiling=None if background == "author" else 7.2)
    DESIGNS = {key: trial.Design(frame, key[1]) for key, frame in data.groupby(trial.KEY[:-1])}
    BACKEND = setup_backend()
    train, test = trial.Design(data, 2019), trial.Design(data, 2020)
    train_keys = [key for key in DESIGNS if key[1] == 2019]
    test_keys = [key for key in DESIGNS if key[1] == 2020]
    train_rows, test_rows = group_ids(train, train_keys), group_ids(test, test_keys)
    if free_stress:
        MODEL_CLASS = allocation_network or FreeStressMLP
    elif weak_start:
        MODEL_CLASS = WeakStartDirectNitrogenMLP
    elif direct:
        MODEL_CLASS = DirectNitrogenMLP
    else:
        MODEL_CLASS = AllocationModels
    PARTITION_CLASS = partitioning_component
    model = MODEL_CLASS()
    initial = parameters_to_vector(model.parameters()).detach().numpy().copy()
    if resume_weights is not None:
        recovered = np.array(json.loads(resume_weights.read_text())["best_weights"])
        if recovered.shape != initial.shape or not np.isfinite(recovered).all():
            raise ValueError("The checkpoint weights do not match this allocation model")
        initial = recovered
    suffix = ("_weak_start" if weak_start else "") + ("_resumed" if resume_weights else "")
    if output_dir is not None:
        output = Path(output_dir)
    elif free_stress:
        output = HERE / f"diff_free_{background}{suffix}"
    elif direct:
        output = HERE / f"diff_direct_{background}{suffix}"
    else:
        output = HERE / f"diff_{background}"
    output.mkdir(exist_ok=True)
    trace = []
    with mp.get_context("fork").Pool(workers, initializer=trial.quiet_worker) as pool:
        def dispatch(keys, phase, weights=None, scales=None):
            return pool.map(group_worker, [(key, phase, weights, scales) for key in keys], chunksize=1)

        def collect(raw, rows, shape):
            response = {}
            for key, results in raw:
                for name, prediction in results.items():
                    response.setdefault(name, np.full(shape, np.nan))[rows[key]] = prediction
            return response

        stock = collect(dispatch(train_keys, "stock"), train_rows, train.observed[:, :2].shape)["stock"]
        scales = CanopyResiduals(train, stock).scales
        print(f"{background}: differentiable stock runs completed in {perf_counter() - start:.1f} s", flush=True)
        cache = {}

        def objective(weights):
            key = tuple(weights)
            if key not in cache:
                grouped = dispatch(train_keys, "fit", weights, scales)
                losses = sum(values[0] for _, values in grouped)
                gradient = sum(values[1] for _, values in grouped)
                # Light penalty on the neural weights.
                penalty = .00015
                regularized = np.ones_like(weights)
                regularized[list(model.unpenalized)] = 0.
                value = float(losses.sum() + penalty * np.sum(regularized * weights**2))
                gradient = gradient + 2 * penalty * regularized * weights
                if not np.isfinite(value) or not np.isfinite(gradient).all():
                    raise FloatingPointError("Nonfinite diffWOFOST training objective or gradient")
                cache[key] = (value, gradient)
                trace.append(dict(step=len(trace)+1, objective=value, gradient_norm=float(np.linalg.norm(gradient)),
                                  **dict(zip(model.names, losses))))
                print(f"{background} step {len(trace)} {losses.round(4)} at {perf_counter()-start:.1f}s", flush=True)
                pd.DataFrame(trace).to_csv(output / "training_trace.csv", index=False)
                (output / "training_checkpoint.json").write_text(json.dumps({
                    "best_weights": list(min(cache, key=lambda x: cache[x][0])),
                    "epochs": len(trace)
                }, indent=2) + "\n")
            return cache[key]

        if direct or free_stress:
            bounds = [(-7., 7.)] * len(initial)
        else:
            bounds = [(0., 7.)] + [(-7., 7.)] * (len(initial)-1)
        fit = minimize(objective, initial, jac=True, bounds=bounds, method="L-BFGS-B",
                       options=dict(maxiter=max_fun, maxfun=max_fun, ftol=1.e-5 if weak_start else .001,
                                    gtol=1.e-4 if weak_start else .001, maxls=4))
        best = min(cache, key=lambda key: cache[key][0])
        print(f"{background}: fit complete, evaluating 2020 ({fit.message})", flush=True)
        predictions = collect(dispatch(test_keys, "test", best), test_rows, test.observed.shape)

    scores, matched = [], []
    for name, predicted in predictions.items():
        _, dates = trial.evaluation_rows(test, predicted, name)
        matched.append(dates)
        for irrigation in ("all", "W1", "W2"):
            for metric in test.metrics(predicted, None if irrigation == "all" else irrigation):
                scores.append(dict(model=name, year=2020, irrigation=irrigation, **metric))
    vector_to_parameters(torch.tensor(best, dtype=torch.float64), model.parameters())
    curve = None
    if free_stress or direct:
        grid = torch.linspace(0., 1., 21, dtype=torch.float64)
        with torch.no_grad():
            curve = [round(float(value), 4) for value in model(grid)]
    torch.save(model.state_dict(), output / "allocation_weights.pt")
    pd.concat(matched, ignore_index=True).to_csv(output / "matched.csv", index=False)
    pd.DataFrame(scores).to_csv(output / "scores.csv", index=False)
    (output / "fit.json").write_text(json.dumps({
        "training_year": 2019, "test_year": 2020, "background": background,
        "evaluations": len(trace), "optimizer_message": str(fit.message), "best_weights": list(best),
        "training_objective": cache[best][0], "runtime_seconds": perf_counter()-start,
        "resumed_from": str(resume_weights) if resume_weights else None,
        "stress_grid": [round(i / 20, 2) for i in range(21)] if curve else None,
        "multiplier_curve": curve
    }, indent=2) + "\n")
    print(pd.DataFrame(scores).query("irrigation == 'all'").round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("background", choices=["author", "alternative"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-fun", type=int, default=9)
    parser.add_argument("--direct-n", action="store_true", help="Learn the monotone N response directly")
    parser.add_argument("--free-stress", action="store_true",
                        help="Learn an unconstrained multiplier from nitrogen stress alone")
    parser.add_argument("--weak-start", action="store_true", help="Start direct N learning with a weak response")
    parser.add_argument("--resume-weights", type=Path, help="Start from a saved 2019 fit checkpoint")
    args = parser.parse_args()
    if args.weak_start and not args.direct_n:
        parser.error("--weak-start requires the direct-N network")
    if args.free_stress and (args.direct_n or args.weak_start):
        parser.error("--free-stress is a separate model from the direct-N network")
    torch.set_num_threads(1)
    expand = os.path.expanduser
    with tempfile.TemporaryDirectory(prefix="tenden-diff-train-") as workdir:
        with patch("os.path.expanduser", side_effect=lambda path: workdir if path == "~" else expand(path)):
            run(args.input, args.background, args.workers, args.max_fun, args.direct_n, args.weak_start,
                args.resume_weights, args.free_stress)
