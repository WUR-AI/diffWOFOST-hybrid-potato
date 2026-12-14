"""Fit allocation responses in PCSE 6.1 and evaluate on an unseen season."""
import argparse
from copy import deepcopy
from functools import partial
import inspect
import json
import logging
from math import exp
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import textwrap
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
import yaml

from .paths import RESULTS
from .pcse_pathways import test_pathway

HERE = RESULTS


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text())

VARIABLES = ["WLV", "LAI", "WSO", "NamountSO"]
SCALE = np.array([1000., 1., 1000., 1.])
KEY = ["site", "year", "cultivar", "treatment"]
TRAIN_YEAR, TEST_YEAR = 2019, 2020


def response(stress, dvs, *, weights):
    """Bound allocation by the stock fraction, with monotone N response."""
    base, amplitude, stage_rate = weights
    hidden = max(0., stress - stage_rate * max(0., dvs))
    return exp(-(base * stress + amplitude * hidden))


def tuber_target(dvs):
    return float(np.interp(dvs, (1., 1.5, 2.), (.023, .018, .015)))


def stage_dependent_demand(module, target=tuber_target):
    cls = module.N_Demand_Uptake
    source = textwrap.dedent(inspect.getsource(cls.__dict__["calc_rates"].f))
    anchor = "r.NdemandSO = max(mc.NMAXSO * k.WSO - k.NamountSO, 0.) + max(k.GRSO * mc.NMAXSO, 0) * delt"
    if source.count(anchor) != 1:
        raise ValueError("Unexpected PCSE tuber demand equation")
    namespace = dict(vars(module), tuber_target=target)
    exec(compile(source.replace(anchor, anchor.replace("mc.NMAXSO", "tuber_target(k.DVS)")),
                 "<stage tuber demand>", "exec"), namespace)
    return patch.object(cls, "calc_rates", namespace["calc_rates"])


def initialize(folder, irrigations=("W2",), uptake_ceiling: float | None = 7.2):
    global PCSE, WEATHER, TRIALS, PARAMETER_SETS
    import pcse
    from pcse.base import ParameterProvider
    from pcse.crop import wofost81
    from pcse.crop.wofost import leaf_dynamics, n_demand_uptake
    from pcse.decorators import prepare_states
    from pcse.input import ExcelWeatherDataProvider
    from pcse.models import Wofost81_NWLP_MLWB_SNOMIN
    from pcse.util import Afgen

    if pcse.__version__ not in {"6.1.0", "6.1.1"}:
        raise RuntimeError("The case study requires PCSE 6.1.0 or 6.1.1")
    PCSE = SimpleNamespace(provider=ParameterProvider, model=Wofost81_NWLP_MLWB_SNOMIN,
                           wofost81=wofost81, leaf=leaf_dynamics, demand=n_demand_uptake,
                           prepare_states=prepare_states)
    WEATHER = {site: ExcelWeatherDataProvider(folder / "weather" / f"{site.lower()}_weather.xlsx")
               for site in ("Lelystad", "Vredepeel")}
    varieties = load_yaml(folder / "crop/potato.yaml")["CropParameters"]["Varieties"]
    PARAMETER_SETS = {
        cultivar: SimpleNamespace(NMAXLV_TB=Afgen(values["NMAXLV_TB"][0]),
                                  **{name: values[name][0] for name in
                                     ("NCRIT_FR", "NMAXST_FR", "NRESIDLV", "NRESIDST")})
        for cultivar, values in varieties.items()
    }
    TRIALS, observations = {}, []
    for path in sorted((folder / "agro").glob("*_W[12]N[012]_*_agro.yaml")):
        site, treatment, year, cultivar, _ = path.stem.split("_")
        irrigation, nitrogen = treatment[:2], treatment[2:]
        if irrigation not in irrigations:
            continue
        key = site, int(year), cultivar, treatment
        crop = {k: v[0] for k, v in varieties[cultivar].items() if k != "Metadata"}
        crop["OMEGAC"] = .7
        if uptake_ceiling is not None:
            crop["RNUPTAKEMAX"] = uptake_ceiling
        soil = load_yaml(folder / "soil" / f"{site}_{cultivar}_soil.yaml")
        settings = load_yaml(folder / "site" / f"{site}_{year}_{cultivar}_site.yaml")
        agro = load_yaml(path)["AgroManagement"]
        obs = pd.read_excel(folder / "obs/means" / f"{site}_{cultivar}_{year}_{irrigation}_{nitrogen}_obs_means.xlsx",
                            usecols=["DATE", *VARIABLES])
        dates = tuple(obs.DATE.dt.date)
        TRIALS[key] = (crop, soil, settings, agro, dates)
        observations.append(obs.rename(columns={"DATE": "date"}).assign(**dict(zip(KEY, key))))
    if len(TRIALS) != 36 * len(irrigations):
        raise ValueError(f"Expected 36 treatments per irrigation regime, found {len(TRIALS)}")
    return pd.concat(observations, ignore_index=True)


def simulate(task):
    key, pathway, weights, response_fn = task
    site, year, cultivar, treatment = key
    crop, soil, settings, agro, dates = deepcopy(TRIALS[key])
    params = PCSE.provider(cropdata=crop, soildata=soil, sitedata=settings)
    rule = None if weights is None else partial(response_fn, weights=weights)
    leaf_patch = test_pathway(PCSE.wofost81, PCSE.leaf, PCSE.prepare_states, PARAMETER_SETS,
                              pathway, allocation_response=rule)
    with leaf_patch(site, year, cultivar, treatment):
        engine = PCSE.model(params, WEATHER[site], agro, output_vars=VARIABLES)
        engine.run_till_terminate()
    output = {row["day"]: [row[var] for var in VARIABLES] for row in engine.get_output()}
    array = np.array([output.get(day, [np.nan] * len(VARIABLES)) for day in dates], dtype=float)
    return array / SCALE


class Design:
    def __init__(self, observations, year):
        frame = observations.loc[observations.year.eq(year)].reset_index(drop=True)
        frame["irrigation"] = frame.treatment.str[:2]
        frame["nitrogen"] = frame.treatment.str[2:]
        self.group_keys = KEY[:-1] + ["irrigation"]
        self.keys = list(frame.groupby(KEY, sort=False).indices)
        self.index = frame.groupby(KEY, sort=False).indices
        self.observed = frame[VARIABLES].to_numpy(dtype=float) / SCALE
        self.frame = frame
        self.peak = frame.loc[frame.nitrogen.eq("N2")].groupby(self.group_keys).LAI.idxmax()
        dates = frame.set_index(self.group_keys).index.map(frame.loc[self.peak].set_index(self.group_keys).date)
        self.through_peak = frame.date.le(dates).to_numpy()
        shots = frame.groupby(self.group_keys + ["date"], sort=False).indices
        pairs = [(idx[frame.nitrogen.iloc[idx].eq("N0").to_numpy()][0],
                  idx[frame.nitrogen.iloc[idx].eq("N2").to_numpy()][0])
                 for idx in shots.values()
                 if {"N0", "N2"}.issubset(frame.nitrogen.iloc[idx])]
        self.n0, self.n2 = np.array(pairs).T
        self.harvest = np.zeros(len(frame), dtype=bool)
        self.harvest[frame.dropna(subset="WSO").groupby(KEY).date.idxmax()] = True

    def predict(self, pool, pathway, weights=None, response_fn=response):
        blocks = pool.map(simulate, [(key, pathway, weights, response_fn) for key in self.keys])
        predicted = np.empty_like(self.observed)
        for key, block in zip(self.keys, blocks):
            predicted[self.index[key]] = block
        return predicted

    def metrics(self, predicted, irrigation=None):
        records = []
        selected = self.frame.irrigation.eq(irrigation).to_numpy() if irrigation else True
        for i, var in enumerate(VARIABLES):
            window = self.harvest if var in {"WSO", "NamountSO"} else self.through_peak
            valid = np.isfinite(self.observed[:, i]) & window & selected
            if not np.isfinite(predicted[valid, i]).all():
                raise ValueError(f"Missing simulated values on measured {var} dates")
            errors = predicted[valid, i] - self.observed[valid, i]
            pairs = valid[self.n0] & valid[self.n2]
            obs_gap = self.observed[self.n2[pairs], i] - self.observed[self.n0[pairs], i]
            sim_gap = predicted[self.n2[pairs], i] - predicted[self.n0[pairs], i]
            gap = self.frame.iloc[self.n2[pairs]][self.group_keys].assign(observed=obs_gap, simulated=sim_gap)
            gap = gap.groupby(self.group_keys).mean()
            records.append(dict(variable=var, n=int(valid.sum()), groups=len(gap),
                                level_rmse=float(np.sqrt(np.mean(errors**2))),
                                observed_response=float(gap.observed.mean()),
                                simulated_response=float(gap.simulated.mean()),
                                response_rmse=float(np.sqrt(np.mean((gap.simulated-gap.observed)**2)))))
        return records


def leaf_loss_components(metrics):
    return np.array([[item["level_rmse"], item["response_rmse"]] for item in metrics[:2]]) ** 2


def quiet_worker():
    # PCSE opens a rotating log before fork. Workers do not share that handler.
    root = logging.getLogger()
    for handler in root.handlers[:]:
        if isinstance(handler, logging.FileHandler):
            root.removeHandler(handler)
            handler.close()


def evaluation_rows(design, prediction, name):
    year = int(design.frame.year.iloc[0])
    scores = [dict(model=name, year=year, **row) for row in design.metrics(prediction)]
    result = design.frame[KEY + ["date"]].copy()
    for i, var in enumerate(VARIABLES):
        result[f"{var}_observed"] = design.observed[:, i]
        result[f"{var}_predicted"] = prediction[:, i]
    result["through_peak_lai"] = design.through_peak
    result["harvest"] = design.harvest
    return scores, result.assign(model=name)


def experiment(folder, workers):
    observations = initialize(folder)
    train, test = Design(observations, TRAIN_YEAR), Design(observations, TEST_YEAR)
    with stage_dependent_demand(PCSE.demand), mp.get_context("fork").Pool(workers, initializer=quiet_worker) as pool:
        fixed = {"stock": ("stock", None), "fixed_allocation": ("allocation", None),
                 "combined_rice": ("combined", None)}
        predictions = {name: train.predict(pool, *model) for name, model in fixed.items()}
        normalizer = leaf_loss_components(train.metrics(predictions["stock"]))
        trace, cache = [], {}

        def loss(weights):
            key = tuple(float(w) for w in weights)
            if key not in cache:
                prediction = train.predict(pool, "allocation", key)
                value = float(np.mean(leaf_loss_components(train.metrics(prediction)) / normalizer))
                cache[key] = (value, prediction)
                trace.append(dict(a=key[0], b=key[1], c=key[2], loss=value))
                print(f"{len(trace):02d} {key} {value:.5f}", flush=True)
            return cache[key][0]

        simple = minimize_scalar(lambda a: loss((a, 0., 0.)), bounds=(0., 6.), method="bounded",
                                 options={"xatol": .04, "maxiter": 16})
        simple_weights = (float(simple.x), 0., 0.)
        print("Scalar calibrated", simple_weights, flush=True)
        # One learned ReLU interaction plus a linear N-stress term.
        # The scalar rule is nested at b = 0.
        start = (simple.x, .6, .35)
        neural = minimize(loss, start, bounds=((0., 6.), (0., 6.), (0., 1.5)), method="Powell",
                          options={"maxfev": 45, "xtol": .06, "ftol": .002})
        stage_weights = min((key for key in cache if key[1] > 0), key=lambda key: cache[key][0])
        neural_weights = min((simple_weights, stage_weights), key=lambda key: cache[key][0])
        learned = {"fitted_scalar": simple_weights, "fitted_neural": neural_weights,
                   "nonzero_neural": stage_weights}
        predictions.update({name: cache[weights][1] for name, weights in learned.items()})
        fixed.update({name: ("allocation", weights) for name, weights in learned.items()})

        scores, matched = [], []
        for name, model in fixed.items():
            for design, prediction in ((train, predictions[name]), (test, test.predict(pool, *model))):
                rows, result = evaluation_rows(design, prediction, name)
                scores.extend(rows)
                matched.append(result)
        pd.DataFrame(scores).to_csv(HERE / "scores.csv", index=False)
        pd.concat(matched, ignore_index=True).to_csv(HERE / "matched.csv", index=False)
        pd.DataFrame(trace).to_csv(HERE / "training_trace.csv", index=False)
        fit = dict(train_year=TRAIN_YEAR, test_year=TEST_YEAR,
                   simple_weights=simple_weights, neural_weights=neural_weights,
                   simple_train_loss=cache[simple_weights][0], neural_train_loss=cache[neural_weights][0],
                   nonzero_neural_weights=stage_weights, nonzero_neural_train_loss=cache[stage_weights][0],
                   neural_optimizer_message=str(neural.message), training_evaluations=len(trace))
        (HERE / "fit.json").write_text(json.dumps(fit, indent=2) + "\n")
        print(pd.DataFrame(scores).round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    expand = os.path.expanduser
    with tempfile.TemporaryDirectory(prefix="tenden-allocation-learning-") as workdir:
        with patch("os.path.expanduser", side_effect=lambda path: workdir if path == "~" else expand(path)):
            experiment(args.input_dir, args.workers)
