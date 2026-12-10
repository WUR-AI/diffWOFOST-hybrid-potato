"""Compare the frozen N allocation with stock WOFOST on all measured crop variables."""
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
from .paths import DATA

MODELS = ("original_stock", "matched_stock", "learned_allocation")

def run_group(key):
    design = fit.DESIGNS[key]
    keys = design.keys
    crop = fit.trial.TRIALS[keys[0]][0]
    members = len(keys)
    def gate(stress, dvs):
        split = 2 * members
        return torch.cat((torch.ones_like(stress[:split]), MODEL(stress[split:])))

    rows = ()
    with torch.no_grad():
        sim = fit.BACKEND(keys[0], gate, batch=keys * len(MODELS),
                          uptake_ceiling=np.repeat([crop["RNUPTAKEMAX"], 7.2, 7.2], members),
                          tuber_target=np.repeat([crop["NMAXSO"], .014, .014], members))
        rows = []
        for i, member in enumerate(keys):
            for day in fit.trial.TRIALS[member][-1]:
                sim_day = sim.get(day, {})
                for j, model in enumerate(MODELS):
                    slot = j*members+i
                    values = {var: float(sim_day[var][slot]) for var in [*fit.trial.VARIABLES, "NamountLV"]
                              if sim_day.get(var) is not None}
                    if all(var in values for var in ("WLV", "WST", "WSO")):
                        values["TAGB"] = sum(values[var] for var in ("WLV", "WST", "WSO"))
                    rows.append(dict(zip(fit.trial.KEY, member), date=pd.Timestamp(day), model=model, **values))
    gc.collect()
    return rows

def run(folder, workers):
    global MODEL
    space = fit.HERE / "diff_direct_alternative"
    MODEL = fit.DirectNitrogenMLP()
    MODEL.load_state_dict(torch.load(space / "allocation_weights.pt", weights_only=True))
    fit.trial.VARIABLES = [*fit.trial.VARIABLES, "WST"]
    fit.trial.SCALE = np.r_[fit.trial.SCALE, 1000.]
    data = fit.trial.initialize(folder, irrigations=("W1", "W2"), uptake_ceiling=None).query("year == 2020").copy()
    fit.DESIGNS = {key: fit.trial.Design(frame, 2020) for key, frame in data.groupby(fit.trial.KEY[:-1])}
    fit.BACKEND = fit.setup_backend()
    with mp.get_context("fork").Pool(workers, initializer=fit.trial.quiet_worker) as pool:
        pred = pd.DataFrame([row for block in pool.map(run_group, fit.DESIGNS, chunksize=1) for row in block])
    keys = fit.trial.KEY + ["date"]
    obs = data.melt(id_vars=keys, value_vars=fit.trial.VARIABLES, var_name="variable",
                    value_name="observed").dropna(subset="observed")
    supplied = pd.read_csv(DATA / "matched_observations.csv",
                           parse_dates=["date"]).query("year == 2020 and variable in ['TAGB','NamountLV']")
    obs = pd.concat([obs, supplied[keys+["variable","observed"]]], ignore_index=True)
    predicted = pred.melt(id_vars=keys+["model"], var_name="variable", value_name="simulated")
    matched = obs.merge(predicted, on=keys+["variable"], how="left", validate="one_to_many")
    valid_counts = matched.loc[matched.simulated.notna()].groupby(["model","variable"]).size().unstack()
    assert valid_counts.nunique().eq(1).all()
    matched = matched.dropna(subset=["simulated"]).sort_values("date")
    results = []
    for (model, var), group in matched.groupby(["model","variable"]):
        windows = {"season": group}
        if var in {"WSO", "NamountSO"}:
            windows["harvest"] = group.groupby(fit.trial.KEY).tail(1)
        if var == "NamountSO":
            windows.pop("season")
        scale = 1000 if var in {"WLV","WST","WSO","TAGB"} else 1
        for window, season in windows.items():
            error = (season.simulated - season.observed)/scale
            pairs = season.loc[season.treatment.str.endswith(("N0","N2"))].copy()
            pairs["water"], pairs["N"] = pairs.treatment.str[:2], pairs.treatment.str[2:]
            dims = fit.trial.KEY[:-1]+["water"]
            wide = pairs.pivot(index=dims+["date"], columns="N", values=["observed","simulated"]).dropna()
            gap = (wide.xs("N2",axis=1,level=1)-wide.xs("N0",axis=1,level=1)).groupby(level=dims).mean()/scale
            results.append(dict(model=model, variable=var, period=window, n=len(season), rmse=np.sqrt(np.mean(error**2)),
                                bias=error.mean(), observed_N_response=gap.observed.mean(),
                                simulated_N_response=gap.simulated.mean(),
                                N_response_rmse=np.sqrt(np.mean((gap.simulated-gap.observed)**2))))
    results = pd.DataFrame(results)
    results.to_csv(space / "other_crop_variables_2020.csv", index=False)
    print(results.round(3).to_string(index=False), flush=True)

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    torch.set_num_threads(1)
    expand = os.path.expanduser
    with tempfile.TemporaryDirectory(prefix="tenden-other-crop-") as workdir:
        with patch("os.path.expanduser",side_effect=lambda path:workdir if path=="~" else expand(path)):
            run(args.input,args.workers)
