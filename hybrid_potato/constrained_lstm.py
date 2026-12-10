"""Fair, full-season comparison of ordinary and shape-constrained canopy LSTMs."""
from argparse import ArgumentParser
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import softplus

from .lstm import DAYS, HERE, ROOT, SEEDS, Sequences, archived_stock, features, trial

BASE_TEMPERATURE = 3.
PEAK_RAMP = 120.
REBOUND_THRESHOLD = .10


class CanopySequences(Sequences):
    def __init__(self, design, stock, covariates):
        super().__init__(design, stock, covariates)
        tmin, tmax = self.x[..., 1], self.x[..., 2]
        age = self.x[..., 7]
        real_day = torch.arange(DAYS)[None, :] < self.lengths[:, None]
        self.planted = (age >= 0) & real_day
        daily_heat = (.5 * (tmin+tmax) - BASE_TEMPERATURE).clamp_min(0) * self.planted
        self.heat = torch.cumsum(daily_heat, dim=1)
        self.x = torch.cat((self.x, self.heat.unsqueeze(-1)), dim=-1)

    def trajectory(self, model, normalization):
        center, width = normalization
        return model((self.x-center)/width, self.heat, self.planted)

    def matched(self, model, normalization):
        return self.trajectory(model, normalization)[self.plot, self.day]


class CanopyLSTM(nn.Module):
    def __init__(self, inputs, hidden, constrained):
        super().__init__()
        self.constrained = constrained
        self.sequence = nn.LSTM(inputs, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 4 if constrained else 2)
        if constrained:
            # One fitted thermal transition per output, bounded to the crop season.
            self.peak_location = nn.Parameter(torch.tensor([-.15, -.15]))
            self.register_buffer("growth_scale", torch.tensor([.025, .09]))

    def forward(self, sequence, heat, planted):
        h, _ = self.sequence(sequence)
        rates = softplus(self.head(h))
        if not self.constrained:
            return rates
        peak = 450. + 1400. * torch.sigmoid(self.peak_location)
        phase = (heat.unsqueeze(-1) - peak) / PEAK_RAMP
        active = planted.unsqueeze(-1)
        growth_gate = (-phase).clamp(0, 1) * active
        loss_gate = phase.clamp(0, 1) * active
        growth = rates[..., :2] * growth_gate * self.growth_scale
        hazard = rates[..., 2:] * loss_gate * .04
        return growth.cumsum(dim=1) * torch.exp(-hazard.cumsum(dim=1))


def train(train, validation, hidden, seed, epochs, constrained):
    torch.manual_seed(seed)
    norm = train.statistics()
    model = CanopyLSTM(train.x.size(-1), hidden, constrained)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=.003)
    best_loss, best_epoch, stale = float("inf"), 0, 0
    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = train.loss(train.matched(model, norm))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if validation is not None:
            with torch.no_grad():
                error = float(validation.loss(validation.matched(model, norm)))
            if error < best_loss - 1.e-4:
                best_loss, best_epoch, stale = error, epoch+1, 0
            else:
                stale += 1
                if stale >= 35:
                    break
    return model, norm, best_loss, best_epoch


def canopy_metrics(test, trajectory, model, seed):
    prediction = trajectory[test.plot, test.day].detach().numpy()
    spec = test.design
    records, checks, matched = [], [], spec.frame[trial.KEY+["date"]].copy()
    for i, var in enumerate(trial.VARIABLES[:2]):
        matched[f"{var}_observed"], matched[f"{var}_predicted"] = spec.observed[:, i], prediction[:, i]
        for group in ("all", "W1", "W2"):
            in_group = np.ones(len(matched), dtype=bool) if group == "all" else spec.frame.irrigation.eq(group).to_numpy()
            windows = {"season": True, "canopy_build_up": test.observed_peak_window}
            for window, mask in windows.items():
                valid = np.isfinite(spec.observed[:, i]) & in_group & mask
                paired = valid[spec.n0] & valid[spec.n2]
                n0, n2 = spec.n0[paired], spec.n2[paired]
                gaps = spec.frame.iloc[n2][spec.group_keys].assign(
                    actual=spec.observed[n2,i]-spec.observed[n0,i], simulation=prediction[n2,i]-prediction[n0,i])
                gaps = gaps.groupby(spec.group_keys).mean()
                error = prediction[valid,i] - spec.observed[valid,i]
                records.append(dict(model=model, seed=seed, irrigation=group, variable=var, period=window,
                                    n=int(valid.sum()), rmse=np.sqrt(np.mean(error**2)), bias=error.mean(),
                                    observed_N_response=gaps.actual.mean(), simulated_N_response=gaps.simulation.mean(),
                                    N_response_rmse=np.sqrt(np.mean((gaps.simulation-gaps.actual)**2))))
    for plot, key in enumerate(spec.keys):
        dates = spec.index[key]
        valid = np.isfinite(spec.observed[dates,1])
        peaks = dates[valid]
        peak_obs = peaks[spec.observed[peaks,1].argmax()]
        real = trajectory[plot, :test.lengths[plot], :].detach().numpy()
        lai = real[:,1]
        assert np.isfinite(real).all() and (real >= 0).all()
        peak_sim = int(lai.argmax())
        def rebound(series):
            return float(np.max(series - np.minimum.accumulate(series)))
        obs_day = test.day[peak_obs]
        checks.append(dict(model=model, seed=seed, **dict(zip(trial.KEY,key)),
                           observed_peak_day=int(obs_day), predicted_peak_day=peak_sim, days_after_observed_peak=len(lai)-1-int(obs_day),
                           after_observed_peak_rebound=rebound(lai[obs_day:]),
                           after_predicted_peak_rebound=rebound(lai[peak_sim:]),
                           measured_rebound=rebound(spec.observed[peaks[peaks>=peak_obs],1]),
                           has_negative_prediction=bool((real < 0.).any())))
    return records, checks, matched.assign(model=model, seed=seed)


def run(folder, window, fixed_width=None):
    observations = trial.initialize(folder, irrigations=("W1","W2"), uptake_ceiling=None)
    cultivars = sorted({key[2] for key in trial.TRIALS if key[1]==2019})
    covariates = {key: features(key,cultivars) for key in trial.TRIALS}
    if window == "season":
        ref = pd.read_csv(ROOT/"data"/"pcse610-herman-corrected"/"daily.csv",parse_dates=["day"],
                          usecols=trial.KEY+["day", *trial.VARIABLES]).rename(columns={"day":"date"})
    else:
        reference = pd.read_csv(HERE/"diff_author/matched.csv",parse_dates=["date"]).query("model == 'stock'")
        ref = reference[trial.KEY+["date"]].copy()
        for var, scale in zip(trial.VARIABLES, trial.SCALE):
            ref[var] = reference[f"{var}_predicted"]*scale
    held = (observations.site.eq("Lelystad") & observations.cultivar.eq("Innovator") |
            observations.site.eq("Vredepeel") & observations.cultivar.eq("Festien"))

    def dataset(mask, year):
        spec = trial.Design(observations.loc[mask],year)
        observed_peak_window = spec.through_peak
        if window == "season":
            spec.through_peak = np.ones(len(spec.frame),dtype=bool)
        result = CanopySequences(spec,archived_stock(spec,ref),covariates)
        result.observed_peak_window = observed_peak_window
        return result

    train_inner, valid = dataset(~held,2019), dataset(held,2019)
    train_all, test = dataset(observations.year.eq(2019),2019), dataset(observations.year.eq(2020),2020)
    scores, shape, dated, tunes, architectures = [], [], [], [], []
    name = "lstm_constraint_comparison" if window == "season" else "lstm_constraint_canopy_fit"
    out = HERE/(name if fixed_width is None else f"{name}_width{fixed_width}")
    out.mkdir(exist_ok=True)
    for name in ("ordinary","constrained"):
        constrained = name=="constrained"
        trials = []
        for hidden in (8,16,32) if fixed_width is None else (fixed_width,):
            for seed in SEEDS:
                _, _, val, epoch = train(train_inner,valid,hidden,seed,240,constrained)
                trials.append(dict(model=name,width=hidden,seed=seed,validation_loss=val,epoch=epoch))
        tuning = pd.DataFrame(trials)
        tunes.append(tuning)
        width = int(tuning.groupby("width").validation_loss.mean().idxmin())
        epochs = max(1,int(tuning.query("width == @width").epoch.median()))
        print(f"{name}: width={width}, 2019-selected epochs={epochs}",flush=True)
        for seed in SEEDS:
            model, norm, _, _ = train(train_all,None,width,seed,epochs,constrained)
            with torch.no_grad():
                trajectory = test.trajectory(model,norm)
            r,c,m = canopy_metrics(test,trajectory,name,seed)
            if constrained:
                assert max(item["after_predicted_peak_rebound"] for item in c) < 1.e-6
            scores.extend(r)
            shape.extend(c)
            dated.append(m)
            peaks = (450.+1400.*torch.sigmoid(model.peak_location)).tolist() if constrained else [np.nan]*2
            architectures.append(dict(model=name,seed=seed,width=width,epochs=epochs,
                                      parameters=sum(p.numel() for p in model.parameters()),
                                      leaf_mass_peak_GDD=peaks[0],LAI_peak_GDD=peaks[1]))
            torch.save(dict(state_dict=model.state_dict(), center=norm[0], scale=norm[1],
                            width=width, input_size=train_all.x.size(-1), constrained=constrained),
                       out/f"{name}_seed_{seed}.pt")
    pd.concat(tunes,ignore_index=True).to_csv(out/"validation.csv",index=False)
    pd.DataFrame(architectures).to_csv(out/"settings.csv",index=False)
    pd.DataFrame(scores).to_csv(out/"2020_scores.csv",index=False)
    pd.DataFrame(shape).to_csv(out/"2020_rebounds.csv",index=False)
    pd.concat(dated,ignore_index=True).to_csv(out/"2020_matched.csv",index=False)
    print(pd.DataFrame(scores).query("irrigation == 'all'").round(3).to_string(index=False),flush=True)
    diag = pd.DataFrame(shape)
    for col in ("after_observed_peak_rebound","after_predicted_peak_rebound"):
        print(col, diag.assign(flag=diag[col].ge(REBOUND_THRESHOLD)).groupby(["model","seed"]).flag.sum().to_dict())

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("--window",choices=("season","canopy"),default="season")
    parser.add_argument("--width",type=int,choices=(8,16,32),help="Fix the recurrent width in both variants")
    args = parser.parse_args()
    torch.set_num_threads(1)
    expand = os.path.expanduser
    with tempfile.TemporaryDirectory(prefix="tenden-lstm-constraints-") as workdir:
        with patch("os.path.expanduser",side_effect=lambda path:workdir if path=="~" else expand(path)):
            run(args.input,args.window,args.width)
