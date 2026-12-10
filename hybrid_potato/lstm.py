"""Refit the tutorial's causal LSTM architecture on the case-study year split."""
from argparse import ArgumentParser
from datetime import timedelta
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import softplus

from . import experiment as trial
from .paths import RESULTS, ROOT
from .residuals import CanopyResiduals

HERE = RESULTS

FEATURE_WEATHER = ("IRRAD", "TMIN", "TMAX", "VAP", "RAIN", "ET0", "WIND")
SEEDS = (13, 37, 61)
DAYS = 240


class LSTM(nn.Module):
    def __init__(self, feature_count, hidden):
        super().__init__()
        self.sequence = nn.LSTM(feature_count, hidden, batch_first=True)
        self.output = nn.Linear(hidden, 2)

    def forward(self, sequence):
        hidden, _ = self.sequence(sequence)
        return softplus(self.output(hidden))


def features(key, cultivars):
    crop, soil, settings, agro, dates = trial.TRIALS[key]
    start, calendar = next(iter(agro[0].items()))
    planting = calendar["CropCalendar"]["crop_start_date"]
    end = max(dates)
    layers = soil["SoilProfileDescription"]["SoilLayers"]
    thickness = np.array([layer["Thickness"] for layer in layers])
    static = [crop["TDWI"], crop["TSUMEM"], crop["TSUM1"], crop["TSUM2"],
              settings["CO2"], settings["WAV"], sum(settings["NH4I"]), sum(settings["NO3I"]),
              settings["A0SOM"], soil["RDMSOL"], thickness.sum()]
    static.extend(np.average([layer[name] for layer in layers], weights=thickness)
                  for name in ("FSOMI", "RHOD", "Soil_pH", "CNRatioSOMI"))
    static.extend([key[0] == "Vredepeel", *(key[2] == name for name in cultivars)])
    timed = {}
    for handler in calendar["TimedEvents"] or []:
        kind = handler["event_signal"]
        for item in handler["events_table"]:
            day, values = next(iter(item.items()))
            signal = timed.setdefault(day, [0., 0.])
            if kind == "irrigate":
                signal[0] += values["amount"] * values.get("efficiency", 1.)
            elif kind == "apply_n_snomin":
                signal[1] += values["amount"] * (values["f_NH4N"] + values["f_NO3N"])
    length = (end - start).days + 1
    if length > DAYS:
        raise ValueError(f"{key} exceeds the {DAYS}-day sequence")
    rows = []
    cumulative = np.zeros(2)
    for day in (start + timedelta(days=i) for i in range(length)):
        weather = trial.WEATHER[key[0]](day)
        applications = timed.get(day, (0., 0.))
        cumulative += applications
        rows.append([*(getattr(weather, item) for item in FEATURE_WEATHER),
                     (day-planting).days, *applications, *cumulative, *static])
    result = np.zeros((DAYS, len(rows[0])), dtype=np.float32)
    result[:length] = rows
    return result, length, [(day - start).days for day in dates]


class Sequences:
    def __init__(self, design, stock, covariates):
        self.design = design
        self.residuals = CanopyResiduals(design, stock)
        sequences, lengths = [], []
        self.plot = np.empty(len(design.frame), dtype=int)
        self.day = np.empty(len(design.frame), dtype=int)
        for i, key in enumerate(design.keys):
            values, length, dates = covariates[key]
            sequences.append(values)
            lengths.append(length)
            self.plot[design.index[key]] = i
            self.day[design.index[key]] = dates
        self.x = torch.tensor(np.stack(sequences))
        self.lengths = torch.tensor(lengths)
        self.observed = torch.tensor(np.nan_to_num(design.observed[:, :2]), dtype=torch.float32)
        self.gaps = []
        for i in range(2):
            pairs = self.residuals.pairs[i]
            groups = self.residuals.groups[i]
            aggregate = torch.zeros((len(groups), int(pairs.sum())))
            for j, index in enumerate(groups.values()):
                aggregate[j, index] = 1. / len(index)
            self.gaps.append((aggregate, design.n0[pairs], design.n2[pairs]))

    def statistics(self):
        real = self.x[torch.arange(DAYS)[None, :] < self.lengths[:, None]]
        # A channel constant in the fitting sample has no learned response.
        # Mask it at validation and test time as well, including annual CO2.
        varying = real.amax(dim=0) > real.amin(dim=0)
        scale = torch.where(varying, real.std(dim=0).clamp_min(.001), torch.inf)
        return real.mean(dim=0), scale

    def matched(self, model, normalization):
        center, width = normalization
        return model((self.x - center) / width)[self.plot, self.day]

    def loss(self, prediction):
        delta = prediction - self.observed
        pieces = []
        for i, (aggregate, n0, n2) in enumerate(self.gaps):
            pieces.append(delta[self.residuals.valid[:, i], i] / (2 * self.residuals.scales[2*i]))
            pieces.append((aggregate @ (delta[n2, i] - delta[n0, i])) / (2 * self.residuals.scales[2*i+1]))
        return torch.cat(pieces).square().sum()


def fit(training, validation, hidden, seed, max_epochs, stop=True):
    torch.manual_seed(seed)
    norm = training.statistics()
    model = LSTM(training.x.size(-1), hidden)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=.003)
    best = float("inf")
    best_epoch = 0
    stale = 0
    for epoch in range(max_epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = training.loss(training.matched(model, norm))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if validation is not None:
            with torch.no_grad():
                error = float(validation.loss(validation.matched(model, norm)))
            if error < best - 1.e-4:
                best = error
                best_epoch = epoch + 1
                stale = 0
            else:
                stale += 1
                if stop and stale >= 30:
                    break
    return model, norm, best, best_epoch


def archived_stock(design, reference):
    key = trial.KEY + ["date"]
    columns = trial.VARIABLES
    joined = design.frame[key].merge(reference[key + columns], on=key, how="left", validate="one_to_one")
    return joined[columns].to_numpy() / trial.SCALE


def run(folder):
    observations = trial.initialize(folder, irrigations=("W1", "W2"), uptake_ceiling=None)
    keys = [key for key in trial.TRIALS if key[1] == 2019]
    categories = sorted({key[2] for key in keys})
    covariates = {key: features(key, categories) for key in trial.TRIALS}
    ref = pd.read_csv(ROOT / "data" / "pcse610-herman-corrected" / "daily.csv", parse_dates=["day"],
                      usecols=trial.KEY + ["day", *trial.VARIABLES]).rename(columns={"day": "date"})
    held = (observations.site.eq("Lelystad") & observations.cultivar.eq("Innovator") |
            observations.site.eq("Vredepeel") & observations.cultivar.eq("Festien"))
    def design(mask, year):
        spec = trial.Design(observations.loc[mask], year)
        return Sequences(spec, archived_stock(spec, ref), covariates)
    inner_train = design(~held, 2019)
    validation = design(held, 2019)
    training = design(observations.year.eq(2019), 2019)
    test = design(observations.year.eq(2020), 2020)
    validation_results = []
    for width in (8, 16, 32):
        for seed in SEEDS:
            _, _, best, epoch = fit(inner_train, validation, width, seed, 240)
            validation_results.append(dict(width=width, seed=seed, validation_loss=best, epoch=epoch))
    tuning = pd.DataFrame(validation_results)
    width = int(tuning.groupby("width").validation_loss.mean().idxmin())
    epochs = max(1, int(tuning.query("width == @width").epoch.median()))
    print(f"Selected in 2019: width={width}, epochs={epochs}", flush=True)
    records, dated = [], []
    for seed in SEEDS:
        model, norm, _, _ = fit(training, None, width, seed, epochs)
        with torch.no_grad():
            canopy = test.matched(model, norm).numpy()
        frame = test.design.frame[trial.KEY + ["date"]].copy()
        frame["seed"], frame["WLV_predicted"], frame["LAI_predicted"] = seed, canopy[:, 0], canopy[:, 1]
        dated.append(frame)
        for irrigation in ("all", "W1", "W2"):
            mask = test.design.through_peak.copy()
            if irrigation != "all":
                mask &= test.design.frame.irrigation.eq(irrigation).to_numpy()
            for i, var in enumerate(trial.VARIABLES[:2]):
                valid = mask & np.isfinite(test.design.observed[:, i])
                delta = canopy[:, i] - test.design.observed[:, i]
                n0, n2 = test.design.n0, test.design.n2
                pairs = valid[n0] & valid[n2]
                gaps = test.design.frame.iloc[n2[pairs]][test.design.group_keys].assign(
                    observed=test.design.observed[n2[pairs], i] - test.design.observed[n0[pairs], i],
                    simulated=canopy[n2[pairs], i] - canopy[n0[pairs], i])
                gaps = gaps.groupby(test.design.group_keys).mean()
                records.append(dict(seed=seed, irrigation=irrigation, variable=var, n=int(valid.sum()),
                                    level_rmse=float(np.sqrt(np.mean(delta[valid]**2))),
                                    observed_response=gaps.observed.mean(), simulated_response=gaps.simulated.mean(),
                                    response_rmse=float(np.sqrt(np.mean((gaps.observed-gaps.simulated)**2)))))
        torch.save(dict(state_dict=model.state_dict(), center=norm[0], scale=norm[1],
                        width=width, input_size=training.x.size(-1), epochs=epochs), HERE / f"lstm_seed_{seed}.pt")
    tuning.to_csv(HERE / "lstm_validation.csv", index=False)
    pd.DataFrame(records).to_csv(HERE / "lstm_scores.csv", index=False)
    pd.concat(dated, ignore_index=True).to_csv(HERE / "lstm_matched.csv", index=False)
    print(pd.DataFrame(records).round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    expand = os.path.expanduser
    with tempfile.TemporaryDirectory(prefix="tenden-allocation-lstm-") as workdir:
        with patch("os.path.expanduser", side_effect=lambda path: workdir if path == "~" else expand(path)):
            run(args.input)
