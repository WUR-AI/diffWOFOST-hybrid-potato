"""Six-output LSTMs for the Ten Den potato trials.

One recurrent state predicts leaf mass, leaf area, stem mass, tuber mass, leaf
nitrogen and tuber nitrogen. Combined shoot and tuber mass is the sum of the
three organ masses. The constrained network gives leaf mass and leaf area a
single growth phase and a single decline phase.

Within 2019 the fit holds aside Lelystad Innovator and Vredepeel Festien for
validation, and compares 8, 16 and 32 units across seeds 13, 37 and 61. AdamW
uses a learning rate of 0.006 and weight decay of 0.003, with the gradient norm
clipped at 1. A candidate stops after 35 epochs without a validation improvement
of at least 0.0001. The selected width is then refit on all of 2019. The loss
combines scaled state errors and paired N2–N0 contrasts, including tuber dry
matter. The case study uses the ordinary network. This command also fits the
constrained network.

    python -m hybrid_potato.lstm --inputs data \\
        --output results/manuscript_replay/lstm_refit
"""
from argparse import ArgumentParser, RawDescriptionHelpFormatter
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
from .paths import DATA, RESULTS

TARGETS = ("WLV", "LAI", "WST", "WSO", "NamountLV", "NamountSO")
VARIABLES = (*TARGETS, "TAGB")
DIVISORS = np.array([1000., 1., 1000., 1000., 1., 1., 1000.])
OUTPUT_SCALES = (1.1, 3.2, 1.1, 8., 32., 170.)
GROUP = ["site", "year", "cultivar", "irrigation"]
KEY = ["site", "year", "cultivar", "treatment", "date"]
FEATURE_WEATHER = ("IRRAD", "TMIN", "TMAX", "VAP", "RAIN", "ET0", "WIND")
SEEDS = (13, 37, 61)
DAYS = 240
BASE_TEMPERATURE = 3.


def features(key, cultivars):
    """Weather, management and site covariates for one treatment."""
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
                     (day - planting).days, *applications, *cumulative, *static])
    result = np.zeros((DAYS, len(rows[0])), dtype=np.float32)
    result[:length] = rows
    return result, length, [(day - start).days for day in dates]


def read_inputs(folder):
    trial.VARIABLES = list(VARIABLES)
    trial.SCALE = DIVISORS
    observations = trial.initialize(folder, irrigations=("W1", "W2"), uptake_ceiling=None)
    cultivars = sorted({key[2] for key in trial.TRIALS if key[1] == 2019})
    covariates = {key: features(key, cultivars) for key in trial.TRIALS}
    return observations, covariates


class MultiOutputSequence:
    """Aligned driving sequences and the six measured targets."""

    def __init__(self, observations, covariates):
        self.frame = observations.reset_index(drop=True).copy()
        frame = self.frame
        frame["irrigation"] = frame.treatment.str[:2]
        frame["nitrogen"] = frame.treatment.str[2:]
        self.y = frame[list(VARIABLES)].to_numpy(dtype=float) / DIVISORS
        indices = frame.groupby(trial.KEY, sort=False).indices
        self.keys = list(indices)
        self.plot = np.empty(len(frame), dtype=int)
        self.day = np.empty(len(frame), dtype=int)
        data, lengths = [], []
        for i, key in enumerate(self.keys):
            values, length, days = covariates[key]
            self.plot[indices[key]], self.day[indices[key]] = i, days
            data.append(values)
            lengths.append(length)
        self.raw = torch.tensor(np.stack(data))
        self.lengths = torch.tensor(lengths)
        self.real = torch.arange(DAYS)[None, :] < self.lengths[:, None]
        self.planted = self.raw[..., 7].ge(0) & self.real
        self.heat = (((self.raw[..., 1] + self.raw[..., 2]) * .5 - BASE_TEMPERATURE).clamp_min(0)
                     * self.planted).cumsum(dim=1)
        self.x = torch.cat((self.raw, self.heat.unsqueeze(-1)), dim=-1)
        self.harvest = np.zeros(len(frame), dtype=bool)
        self.harvest[frame.dropna(subset="WSO").groupby(trial.KEY).date.idxmax()] = True
        self.targets = torch.tensor(np.nan_to_num(self.y), dtype=torch.float32)
        self.masks = np.isfinite(self.y)
        self.masks[:, VARIABLES.index("NamountSO")] &= self.harvest
        self.pair_groups = {}
        treatments = frame.nitrogen.to_numpy()
        for i, name in enumerate(VARIABLES):
            daily = frame.loc[self.masks[:, i]].groupby(GROUP + ["date"]).groups
            pair = [(positions[treatments[positions] == "N0"][0],
                     positions[treatments[positions] == "N2"][0])
                    for ids in daily.values() for positions in [ids.to_numpy()]
                    if {"N0", "N2"} <= set(treatments[positions])]
            if not pair:
                raise ValueError(f"No paired N response data for {name}")
            n0, n2 = np.array(pair).T
            keys = frame.iloc[n2][GROUP]
            groups = keys.groupby(GROUP, sort=False).indices
            means = torch.zeros((len(groups), len(pair)))
            for j, ids in enumerate(groups.values()):
                means[j, ids] = 1. / len(ids)
            self.pair_groups[name] = (n0, n2, means)

    def normalization(self):
        real = self.x[self.real]
        varying = real.amax(dim=0) > real.amin(dim=0)
        return real.mean(dim=0), torch.where(varying, real.std(dim=0).clamp_min(.001), torch.inf)

    def loss_scales(self):
        levels, gaps = [], []
        floors = np.asarray(OUTPUT_SCALES) * .15
        for i, name in enumerate(TARGETS):
            n0, n2, mean = self.pair_groups[name]
            obs = self.targets[:, i]
            levels.append(max(float(obs[self.masks[:, i]].std()), floors[i]))
            gap = mean @ (obs[n2] - obs[n0])
            gaps.append(max(float(gap.square().mean().sqrt()), floors[i]))
        return torch.tensor(levels, dtype=torch.float32), torch.tensor(gaps, dtype=torch.float32)

    def forward(self, model, norm):
        center, scale = norm
        return model((self.x - center) / scale, self.heat, self.planted)

    def loss(self, trajectory, scales):
        err = trajectory[self.plot, self.day] - self.targets
        levels, responses = scales
        terms = []
        for i, name in enumerate(TARGETS):
            n0, n2, mean = self.pair_groups[name]
            terms.append((err[self.masks[:, i], i] / levels[i]).square().mean())
            terms.append(((mean @ (err[n2, i] - err[n0, i])) / responses[i]).square().mean())
        return torch.stack(terms).mean()


class SharedOutputLSTM(nn.Module):
    """One recurrent state and six outputs. TAGB is assembled from organ predictions."""

    def __init__(self, inputs, hidden, constrained):
        super().__init__()
        self.constrained = constrained
        self.sequence = nn.LSTM(inputs, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 8 if constrained else 6)
        self.register_buffer("scale", torch.tensor(OUTPUT_SCALES))
        if constrained:
            self.peak = nn.Parameter(torch.tensor([-.15, -.15]))
            self.register_buffer("growth_scale", torch.tensor([.025, .09]))

    def forward(self, driving, heat, planted):
        state, _ = self.sequence(driving)
        rates = softplus(self.head(state))
        active = planted.unsqueeze(-1)
        if self.constrained:
            peak = 450. + 1400. * torch.sigmoid(self.peak)
            phase = (heat.unsqueeze(-1) - peak) / 120.
            growth = rates[..., :2] * (-phase).clamp(0, 1) * active * self.growth_scale
            loss = rates[..., 6:] * phase.clamp(0, 1) * active * .04
            canopy = growth.cumsum(dim=1) * torch.exp(-loss.cumsum(dim=1))
            organs = rates[..., 2:6] * self.scale[2:] * active
            physical = torch.cat((canopy, organs), dim=-1)
        else:
            physical = rates * self.scale * active
        aboveground = physical[..., [0, 2, 3]].sum(dim=-1, keepdim=True)
        return torch.cat((physical, aboveground), dim=-1)


def fit(train, validation, width, seed, max_epochs, constrained):
    torch.manual_seed(seed)
    norm, scales = train.normalization(), train.loss_scales()
    model = SharedOutputLSTM(train.x.shape[-1], width, constrained)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=.003)
    best, epoch_best, stale = np.inf, 0, 0
    for epoch in range(max_epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = train.loss(train.forward(model, norm), scales)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if validation is not None:
            with torch.no_grad():
                value = float(validation.loss(validation.forward(model, norm), scales))
            if value < best - 1.e-4:
                best, epoch_best, stale = value, epoch + 1, 0
            else:
                stale += 1
                if stale >= 35:
                    break
    return model, norm, best, epoch_best


def score(matched):
    records = []
    for (model, seed), rows in matched.groupby(["model", "seed"], dropna=False):
        for water in ("all", "W1", "W2"):
            frame = rows if water == "all" else rows.loc[rows.irrigation.eq(water)]
            for name in VARIABLES:
                obs, pred = f"{name}_observed", f"{name}_predicted"
                windows = ("season", "harvest") if name == "WSO" else (
                    ("harvest",) if name == "NamountSO" else ("season",))
                for window in windows:
                    use = frame.loc[frame.harvest] if window == "harvest" else frame
                    use = use.dropna(subset=[obs, pred]).copy()
                    gaps = use.loc[use.nitrogen.isin(["N0", "N2"])].pivot(
                        index=GROUP + ["date"], columns="nitrogen", values=[obs, pred]).dropna()
                    delta = (gaps.xs("N2", axis=1, level=1) - gaps.xs("N0", axis=1, level=1)).groupby(level=GROUP).mean()
                    residual = use[pred] - use[obs]
                    records.append(dict(model=model, seed=seed, irrigation=water, variable=name, window=window,
                                        n=len(use), rmse=np.sqrt(np.mean(residual**2)), bias=residual.mean(),
                                        observed_N_response=delta[obs].mean(), simulated_N_response=delta[pred].mean(),
                                        response_rmse=np.sqrt(np.mean((delta[pred] - delta[obs])**2))))
    return pd.DataFrame(records)


def matched_frame(test, prediction, name, seed):
    data = test.frame[KEY + ["irrigation", "nitrogen"]].copy()
    data["harvest"] = test.harvest
    for i, var in enumerate(VARIABLES):
        data[f"{var}_observed"] = test.y[:, i]
        data[f"{var}_predicted"] = prediction[:, i]
    return data.assign(model=name, seed=seed)


def main(folder, output):
    output.mkdir(parents=True, exist_ok=True)
    data, covariates = read_inputs(folder)
    held = (data.site.eq("Lelystad") & data.cultivar.eq("Innovator") |
            data.site.eq("Vredepeel") & data.cultivar.eq("Festien"))
    training = data.year.eq(2019)
    train = MultiOutputSequence(data.loc[training], covariates)
    inner_train = MultiOutputSequence(data.loc[training & ~held], covariates)
    validation = MultiOutputSequence(data.loc[training & held], covariates)
    test = MultiOutputSequence(data.loc[data.year.eq(2020)], covariates)
    all_scores, all_matches, shape, settings = [], [], [], []
    for name in ("ordinary_shared", "constrained_shared"):
        constrained = name == "constrained_shared"
        candidates = []
        for width in (8, 16, 32):
            for seed in SEEDS:
                _, _, val, epoch = fit(inner_train, validation, width, seed, 240, constrained)
                candidates.append(dict(model=name, width=width, seed=seed, validation_loss=val, epoch=epoch))
        tuning = pd.DataFrame(candidates)
        all_scores.append(tuning)
        width = int(tuning.groupby("width").validation_loss.mean().idxmin())
        epochs = max(1, int(tuning.loc[tuning.width.eq(width), "epoch"].median()))
        print(f"{name}: width {width}, {epochs} epochs selected in 2019", flush=True)
        for seed in SEEDS:
            model, norm, _, _ = fit(train, None, width, seed, epochs, constrained)
            with torch.no_grad():
                daily = test.forward(model, norm).numpy()
            assert np.isfinite(daily).all() and (daily >= 0).all()
            np.testing.assert_allclose(daily[..., 6], daily[..., [0, 2, 3]].sum(axis=-1), atol=2.e-6)
            all_matches.append(matched_frame(test, daily[test.plot, test.day], name, seed))
            for i, key in enumerate(test.keys):
                lai = daily[i, :test.lengths[i], 1]
                late = lai[lai.argmax():]
                rebound = float(np.max(late - np.minimum.accumulate(late)))
                if constrained:
                    assert rebound < 1.e-6
                shape.append(dict(zip(trial.KEY, key), model=name, seed=seed, after_peak_rebound=rebound))
            settings.append(dict(model=name, seed=seed, width=width, epochs=epochs,
                                 parameters=sum(p.numel() for p in model.parameters())))
            torch.save(dict(state_dict=model.state_dict(), normalization=norm, inputs=train.x.shape[-1],
                            width=width, constrained=constrained), output / f"{name}_seed_{seed}.pt")
    matched = pd.concat(all_matches, ignore_index=True)
    matched.to_csv(output / "2020_matched.csv", index=False)
    score(matched).to_csv(output / "2020_scores.csv", index=False)
    pd.concat(all_scores, ignore_index=True).to_csv(output / "2019_validation.csv", index=False)
    pd.DataFrame(shape).to_csv(output / "2020_shape_checks.csv", index=False)
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(score(matched).query("irrigation == 'all'").groupby(["model", "variable", "window"]).rmse.mean().round(3),
          flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=RESULTS / "lstm_runs")
    args = parser.parse_args()
    torch.set_num_threads(1)
    expand = os.path.expanduser
    with tempfile.TemporaryDirectory(prefix="tenden-shared-output-") as workdir:
        with patch("os.path.expanduser", side_effect=lambda path: workdir if path == "~" else expand(path)):
            main(args.inputs, args.output)
