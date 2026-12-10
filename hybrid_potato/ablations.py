"""Cross uptake and tuber demand with stock and frozen learned allocation."""
from argparse import ArgumentParser
import gc
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from . import train as fit


BACKGROUNDS = ("author", "uptake_only", "tuber_target_only", "both_changes")


def group_worker(key):
    design = fit.DESIGNS[key]
    keys = design.keys
    crop = fit.trial.TRIALS[keys[0]][0]
    base_uptake, base_demand = crop["RNUPTAKEMAX"], crop["NMAXSO"]
    uptake = [base_uptake, 7.2, base_uptake, 7.2] * 2
    demand = [base_demand, base_demand, .014, .014] * 2
    n = len(keys)
    def gate(stress, dvs):
        split = len(BACKGROUNDS) * n
        return torch.cat((torch.ones_like(stress[:split]), MODEL(stress[split:])))

    with torch.no_grad():
        sim = fit.BACKEND(keys[0], gate, batch=keys * len(uptake),
                          uptake_ceiling=np.repeat(uptake, n), tuber_target=np.repeat(demand, n))
        results = {}
        for case, (allocation, background) in enumerate(
            (mode, b) for mode in ("stock", "frozen_direct") for b in BACKGROUNDS
        ):
            values = np.full(design.observed.shape, np.nan)
            for i, member in enumerate(keys):
                slot = i + case*n
                for index in design.index[member]:
                    day = design.frame.date.iat[index].date()
                    row = sim.get(day, {})
                    for col, var in enumerate(fit.trial.VARIABLES):
                        value = row.get(var)
                        if value is not None:
                            values[index, col] = float(value[slot]) / fit.trial.SCALE[col]
            results[(allocation, background)] = values
    gc.collect()
    return key, results


def run(folder, workers):
    global MODEL
    space = fit.HERE / "diff_direct_alternative"
    MODEL = fit.DirectNitrogenMLP()
    MODEL.load_state_dict(torch.load(space / "allocation_weights.pt", weights_only=True))
    data = fit.trial.initialize(folder, irrigations=("W1", "W2"), uptake_ceiling=None)
    test = fit.trial.Design(data, 2020)
    fit.DESIGNS = {key: fit.trial.Design(frame, 2020) for key, frame in data.query(
        "year == 2020").groupby(fit.trial.KEY[:-1])}
    fit.BACKEND = fit.setup_backend()
    groups = list(fit.DESIGNS)
    positions = fit.group_ids(test, groups)
    merged = {}
    with mp.get_context("fork").Pool(workers, initializer=fit.trial.quiet_worker) as pool:
        for key, values in pool.map(group_worker, groups, chunksize=1):
            for name, result in values.items():
                merged.setdefault(name, np.full_like(test.observed, np.nan))[positions[key]] = result
    records = []
    matched = []
    for (allocation, background), prediction in merged.items():
        records.extend(dict(background=background, allocation=allocation, **row)
                       for row in test.metrics(prediction))
        _, runs = fit.trial.evaluation_rows(test, prediction, allocation)
        matched.append(runs.assign(background=background))
    table = pd.DataFrame(records)
    table.to_csv(space / "ablation_scores_2020.csv", index=False)
    pd.concat(matched, ignore_index=True).to_csv(space / "ablation_matched_2020.csv", index=False)
    print(table.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(1)
    expand = os.path.expanduser
    with tempfile.TemporaryDirectory(prefix="tenden-diff-ablations-") as workdir:
        with patch("os.path.expanduser", side_effect=lambda path: workdir if path == "~" else expand(path)):
            run(args.input, args.workers)
