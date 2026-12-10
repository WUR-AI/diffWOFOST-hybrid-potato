"""Fit allocation responses by backpropagating through diffWOFOST 8.1/SNOMIN."""
from argparse import ArgumentParser
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
from time import perf_counter
from typing import cast
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from .allocation import AnchoredLeafAllocationMLP, LeafAllocation, LeafAllocationMLP
from .paths import RESULTS as HERE
from .probe import setup_backend, trial
from .residuals import CanopyResiduals

PARTITION_CLASS = None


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
        rows: list[torch.Tensor | None] = [None] * len(frame)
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
        matrix[name] = torch.stack(cast(list[torch.Tensor], rows))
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
        assert model is not None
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


def run(folder, background, workers, max_fun, resume_weights=None, output_dir=None):
    global DESIGNS, BACKEND, TUBER_TARGET, MODEL_CLASS, PARTITION_CLASS
    start = perf_counter()
    TUBER_TARGET = None if background == "author" else .014
    trial.VARIABLES = [*trial.VARIABLES, "WST"]
    trial.SCALE = np.r_[trial.SCALE, 1000.]
    data = trial.initialize(folder, irrigations=("W1", "W2"),
                            uptake_ceiling=None if background == "author" else 7.2)
    # A multi-column groupby yields a tuple, but pandas types the key as Hashable.
    # Annotating DESIGNS itself is a syntax error because the name is global.
    designs: dict[tuple[str, int, str], trial.Design] = {}
    for key, frame in data.groupby(trial.KEY[:-1]):
        group = cast(tuple[str, int, str], key)
        designs[group] = trial.Design(frame, group[1])
    DESIGNS = designs
    BACKEND = setup_backend()
    train, test = trial.Design(data, 2019), trial.Design(data, 2020)
    train_keys = [key for key in DESIGNS if key[1] == 2019]
    test_keys = [key for key in DESIGNS if key[1] == 2020]
    train_rows, test_rows = group_ids(train, train_keys), group_ids(test, test_keys)
    MODEL_CLASS = AnchoredLeafAllocationMLP
    PARTITION_CLASS = LeafAllocation
    model = MODEL_CLASS()
    initial = parameters_to_vector(model.parameters()).detach().numpy().copy()
    if resume_weights is not None:
        recovered = np.array(json.loads(resume_weights.read_text())["best_weights"])
        if recovered.shape != initial.shape or not np.isfinite(recovered).all():
            raise ValueError("The checkpoint weights do not match this allocation model")
        initial = recovered
    suffix = "_resumed" if resume_weights else ""
    if output_dir is not None:
        output = Path(output_dir)
    else:
        output = HERE / f"allocation_refit_{background}{suffix}"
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
                # sum() includes the integer start value 0, so the result is not always an array.
                loss_rows = [np.asarray(values[0], dtype=float) for _, values in grouped]
                losses = np.atleast_1d(np.sum(loss_rows, axis=0))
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

        bounds = [(-7., 7.)] * len(initial)
        fit = minimize(objective, initial, jac=True, bounds=bounds, method="L-BFGS-B",
                       options=dict(maxiter=max_fun, maxfun=max_fun, ftol=.001, gtol=.001, maxls=4))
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
    grid = torch.linspace(0., 1., 21, dtype=torch.float64)
    with torch.no_grad():
        curve = [round(float(value), 4) for value in model(grid)]
    torch.save(model.state_dict(), output / "allocation_weights.pt")
    pd.concat(matched, ignore_index=True).to_csv(output / "matched.csv", index=False)
    pd.DataFrame(scores).to_csv(output / "scores.csv", index=False)
    (output / "fit.json").write_text(json.dumps({
        "training_year": 2019, "test_year": 2020, "background": background,
        "anchored_at_zero_during_training": True,
        "evaluations": len(trace), "optimizer_message": str(fit.message), "best_weights": list(best),
        "training_objective": cache[best][0], "runtime_seconds": perf_counter()-start,
        "resumed_from": str(resume_weights) if resume_weights else None,
        "stress_grid": [round(i / 20, 2) for i in range(21)] if curve else None,
        "multiplier_curve": curve
    }, indent=2) + "\n")
    print(pd.DataFrame(scores).query("irrigation == 'all'").round(4).to_string(index=False), flush=True)


def replay(folder, weights_path, output_dir, workers):
    """Score a saved fit after dividing by its multiplier at zero stress.

    The current report uses a fit anchored during training. This replay also
    accepts checkpoints from earlier fits.
    """
    global DESIGNS, BACKEND, TUBER_TARGET, MODEL_CLASS, PARTITION_CLASS
    start = perf_counter()
    TUBER_TARGET = .014
    trial.VARIABLES = [*trial.VARIABLES, "WST"]
    trial.SCALE = np.r_[trial.SCALE, 1000.]
    data = trial.initialize(folder, irrigations=("W1", "W2"), uptake_ceiling=7.2)
    designs: dict[tuple[str, int, str], trial.Design] = {}
    for key, frame in data.groupby(trial.KEY[:-1]):
        group = cast(tuple[str, int, str], key)
        designs[group] = trial.Design(frame, group[1])
    DESIGNS = designs
    BACKEND = setup_backend()
    test = trial.Design(data, 2020)
    test_keys = [key for key in DESIGNS if key[1] == 2020]
    test_rows = group_ids(test, test_keys)
    MODEL_CLASS = AnchoredLeafAllocationMLP
    PARTITION_CLASS = LeafAllocation
    model = MODEL_CLASS()
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    vector = parameters_to_vector(model.parameters()).detach().numpy()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with mp.get_context("fork").Pool(workers, initializer=trial.quiet_worker) as pool:
        raw = pool.map(group_worker, [(key, "test", vector, None) for key in test_keys], chunksize=1)
        predictions = {}
        for key, results in raw:
            # Fit runs return a loss-and-gradient pair. This replay asks for test runs.
            if not isinstance(results, dict):
                raise TypeError("A test worker must return named predictions")
            for name, prediction in results.items():
                predictions.setdefault(name, np.full(test.observed.shape, np.nan))[test_rows[key]] = prediction
    scores, matched = [], []
    for name, predicted in predictions.items():
        _, dates = trial.evaluation_rows(test, predicted, name)
        matched.append(dates)
        for irrigation in ("all", "W1", "W2"):
            for metric in test.metrics(predicted, None if irrigation == "all" else irrigation):
                scores.append(dict(model=name, year=2020, irrigation=irrigation, **metric))
    grid = torch.linspace(0., 1., 21, dtype=torch.float64)
    with torch.no_grad():
        raw_zero = float(LeafAllocationMLP.forward(model, grid[:1]))
        curve = [round(float(value), 4) for value in model(grid)]
    pd.concat(matched, ignore_index=True).to_csv(output / "matched.csv", index=False)
    pd.DataFrame(scores).to_csv(output / "scores.csv", index=False)
    (output / "fit.json").write_text(json.dumps({
        "training_year": 2019, "test_year": 2020, "background": "alternative",
        "anchored_at_zero": True, "weights": str(weights_path),
        "zero_stress_multiplier_before_anchoring": round(raw_zero, 6),
        "runtime_seconds": perf_counter() - start,
        "stress_grid": [round(i / 20, 2) for i in range(21)],
        "multiplier_curve": curve,
    }, indent=2) + "\n")
    print(pd.DataFrame(scores).query("irrigation == 'all'").round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("background", choices=["author", "alternative"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-fun", type=int, default=9)
    parser.add_argument("--resume-weights", type=Path, help="Start from a saved 2019 fit checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(1)
    expand = os.path.expanduser
    with tempfile.TemporaryDirectory(prefix="tenden-diff-train-") as workdir:
        with patch("os.path.expanduser", side_effect=lambda path: workdir if path == "~" else expand(path)):
            run(args.input, args.background, args.workers, args.max_fun, args.resume_weights)
