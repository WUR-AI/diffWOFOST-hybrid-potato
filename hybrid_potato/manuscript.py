"""Replay the three models shown in the potato case study."""
from datetime import timedelta
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import experiment, lstm
from .probe import setup_backend

WOFOST = "WOFOST"
LEARNED = "WOFOST + learned allocation"
LSTM = "LSTM"
KEY = ["site", "year", "cultivar", "treatment", "date"]
UPTAKE_CEILING = 7.2
TUBER_TARGET = .014


class ShootAllocationNetwork(nn.Module):
    """Map shoot nitrogen stress to leaf and stem allocation multipliers."""

    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(1, 8, dtype=torch.float64)
        self.head = nn.Linear(8, 2, bias=False, dtype=torch.float64)

    def forward(self, stress):
        hidden = torch.tanh(self.hidden(stress.unsqueeze(-1)))
        zero = torch.tanh(self.hidden.bias)
        return torch.exp(self.head(hidden - zero).clamp(-3.5, 0.))

    def partition(self, base, stress):
        root, leaf, stem, tuber = base
        m_leaf, m_stem = self(stress).unbind(-1)
        shoot = 1. - root
        tuber_share = shoot * tuber
        sinks = root + tuber_share
        has_sink = sinks > 1.e-12
        leaf_new = torch.where(has_sink, leaf * m_leaf, leaf)
        stem_new = torch.where(has_sink, stem * m_stem, stem)
        released = shoot * ((leaf - leaf_new) + (stem - stem_new))
        root_gain = released * root / torch.where(has_sink, sinks, 1.)
        remaining_shoot = 1. - root - root_gain
        return (root + root_gain, shoot * leaf_new / remaining_shoot,
                shoot * stem_new / remaining_shoot,
                (tuber_share + released - root_gain) / remaining_shoot)


def partitioning_component():
    from diffwofost.physical_models.crop.partitioning import DVS_Partitioning_N
    from diffwofost.physical_models.utils import Afgen

    class LearnedPartitioning(DVS_Partitioning_N):
        """Use simulated shoot N status to adjust daily allocation."""

        nn_model = None
        nitrogen_parameters = None
        critical_table = None
        stress_log = None

        def initialize(self, day, kiosk, parameters, shape=None, *, nn_model, nitrogen_parameters):
            super().initialize(day, kiosk, parameters, shape)
            self.nn_model = nn_model
            self.nitrogen_parameters = nitrogen_parameters
            self.critical_table = Afgen(parameters["NMAXLV_TB"])
            self.stress_log = nn_model.stress_log

        def calc_rates(self, day, drv):
            base = super().calc_rates(day, drv)
            k, p = self.kiosk, self.nitrogen_parameters
            leaf, stem = k["WLV"], k["WST"]
            critical = p.NCRIT_FR * self.critical_table(k["DVS"]) * (leaf + p.NMAXST_FR * stem)
            residual = p.NRESIDLV * leaf + p.NRESIDST * stem
            gap = critical - residual
            index = torch.where(gap > 0,
                                ((k["NamountLV"] + k["NamountST"] - residual)
                                 / torch.where(gap > 0, gap, 1.)).clamp(.001, 1.),
                                torch.ones_like(gap))
            stress = 1. - index
            if self.stress_log is not None:
                self.stress_log[day] = stress.detach().cpu().numpy().copy()
            fractions = self.nn_model.partition((base.FR, base.FL, base.FS, base.FO), stress)
            self._set_partitioning_states(*fractions)
            self._check_partitioning()
            return self.states.PF

    return LearnedPartitioning

def observation_windows(raw):
    """Recover the N2 peak cutoff and the last observed tuber harvest per treatment."""
    frame = raw.copy()
    frame["irrigation"] = frame.treatment.str[:2]
    frame["nitrogen"] = frame.treatment.str[2:]
    n2_lai = frame.loc[frame.nitrogen.eq("N2")].dropna(subset="LAI")
    peaks = n2_lai.loc[n2_lai.groupby(lstm.GROUP).LAI.idxmax(), lstm.GROUP + ["date"]]
    return frame.merge(peaks.rename(columns={"date": "peak"}), on=lstm.GROUP, validate="m:1")


def replay(root, allocation_weights=None):
    """Run archived fits against author inputs without downloading or fitting weights."""
    root = Path(root)
    torch.set_num_threads(1)
    expand = os.path.expanduser
    with tempfile.TemporaryDirectory(prefix="tenden-replay-") as home:
        with patch("os.path.expanduser", side_effect=lambda path: home if path == "~" else expand(path)):
            return _replay(root, allocation_weights)


def _replay(root, allocation_weights):
    raw, covariates = lstm.read_inputs(root / "data")
    frames = observation_windows(raw)
    checkpoint = allocation_weights or root / "results/manuscript/roots_and_tubers.pt"
    network = ShootAllocationNetwork()
    network.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    network.eval()
    experiment.VARIABLES = [*lstm.TARGETS, "ADMI", "PGASS", "WRT"]
    run = setup_backend()
    learned_partitioning = partitioning_component()

    matched, daily, fitting_stress = [], [], []
    example = ("Lelystad", 2020, "Fontane")
    with torch.no_grad():
        for key, group in frames.groupby(["site", "year", "cultivar"]):
            cases = sorted(case for case in experiment.TRIALS if case[:3] == key)
            members = {case[-1]: i for i, case in enumerate(cases)}
            common = dict(batch=cases, tuber_target=TUBER_TARGET, uptake_ceiling=UPTAKE_CEILING)
            network.stress_log = {} if key[1] == 2019 else None
            if key[1] == 2019:
                data = run(cases[0], **common, until=group.peak.max().date(),
                           nn_model=network, partitioning_class=learned_partitioning)
                peaks = group.groupby("irrigation").peak.first().to_dict()
                for day, stress in network.stress_log.items():
                    state = data.get(day, {})
                    if any(state.get(v) is None for v in ("ADMI", "PGASS", "FL", "FS", "FO", "DVS")):
                        continue
                    fitting_stress.extend(stress[i] for i, case in enumerate(cases)
                                          if day <= peaks[case[-1][:2]].date() and state["DVS"][i] >= 0)
                continue
            for name in (WOFOST, LEARNED):
                model_options = (dict(nn_model=network, partitioning_class=learned_partitioning)
                                 if name == LEARNED else {})
                data = run(cases[0], **common, **model_options)
                table = group[KEY + ["irrigation", "nitrogen", "peak"]].copy()
                table["harvest"] = group.date.eq(group.dropna(subset="WSO").groupby(experiment.KEY).date.transform("max"))
                for var, scale in zip(lstm.TARGETS, lstm.DIVISORS):
                    table[f"{var}_observed"] = group[var] / scale
                    table[f"{var}_predicted"] = [float(data[row.date.date()][var][members[row.treatment]]) / scale
                                                for row in group.itertuples(index=False)]
                matched.append(table.assign(model=name, seed=0))
                if key == example:
                    daily.extend(dict(model=name, date=pd.Timestamp(day), nitrogen=case[-1][2:],
                                      lai=float(values["LAI"][i]), seed=0)
                                 for day, values in data.items() if values["LAI"] is not None
                                 for i, case in enumerate(cases) if case[-1].startswith("W2"))

        test = lstm.MultiOutputSequence(raw.loc[raw.year.eq(2020)], covariates)
        test_peaks = frames.loc[frames.year.eq(2020), KEY + ["peak"]]
        for seed in (13, 37, 61):
            path = root / f"results/lstm_runs/ordinary_shared_seed_{seed}.pt"
            state = torch.load(path, weights_only=True, map_location="cpu")
            model = lstm.SharedOutputLSTM(state["inputs"], state["width"], state["constrained"])
            model.load_state_dict(state["state_dict"])
            trajectory = test.forward(model.eval(), state["normalization"]).numpy()
            rows = lstm.matched_frame(test, trajectory[test.plot, test.day], LSTM, seed)
            matched.append(rows.merge(test_peaks, on=KEY, validate="1:1"))
            for rate in ("N0", "N1", "N2"):
                case = (*example, f"W2{rate}")
                i = test.keys.index(case)
                start = next(iter(experiment.TRIALS[case][3][0]))
                daily.extend(dict(model=LSTM, date=pd.Timestamp(start + timedelta(days=j)),
                                  nitrogen=rate, lai=float(trajectory[i, j, 1]), seed=seed)
                             for j in range(test.lengths[i]))
        stress_grid = torch.linspace(0, 1, 1001, dtype=torch.float64)
        multipliers = pd.DataFrame(network(stress_grid).numpy(), columns=["leaf", "stem"])
        multipliers["stress"] = stress_grid.numpy()
    return pd.concat(matched, ignore_index=True), pd.DataFrame(daily), multipliers, np.asarray(fitting_stress)


def scores(predictions):
    """Report each fitted run, with repeated dates retained as treatment means."""
    groups = []
    for stratum in ["overall", "site", "cultivar", "nitrogen", "irrigation"]:
        data = predictions.assign(level="all" if stratum == "overall" else predictions[stratum])
        for (level, model, seed), rows in data.groupby(["level", "model", "seed"]):
            for var, window in [("LAI", rows.date.le(rows.peak)), ("WLV", rows.date.le(rows.peak)),
                                ("WST", rows.date.le(rows.peak)), ("WSO", rows.harvest)]:
                error = (rows.loc[window, f"{var}_predicted"] - rows.loc[window, f"{var}_observed"]).dropna()
                groups.append(dict(stratum=stratum, level=level, model=model, seed=seed,
                                   variable=var, n=len(error), rmse=np.sqrt(error.pow(2).mean()),
                                   bias=error.mean()))
    return pd.DataFrame(groups)


def harvest_response(predictions):
    harvest = predictions.loc[predictions.harvest]
    grouped = harvest.groupby(["model", "seed", "nitrogen"])[["WSO_observed", "WSO_predicted"]].mean()
    return grouped.xs("N2", level="nitrogen") - grouped.xs("N0", level="nitrogen")
