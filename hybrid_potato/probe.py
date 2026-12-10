"""Check forward parity and a gradient through a potato field trajectory."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch

from . import experiment as trial
from .paths import RESULTS

HERE = RESULTS


def weather_rows(provider, start, end):
    current = start
    while current <= end:
        weather = provider(current)
        yield {name: getattr(weather, name) for name in (
            "DAY", "LAT", "LON", "ELEV", "IRRAD", "TMIN", "TMAX", "VAP", "RAIN", "E0", "ES0", "ET0", "WIND"
        )}
        current += timedelta(days=1)


def batch_agromanagement(calendars):
    """Keep the shared crop calendar and broadcast the observed event amounts."""
    batched = deepcopy(calendars[0])
    start, template = next(iter(batched[0].items()))
    events = defaultdict(dict)
    for member, agro in enumerate(calendars):
        (first, calendar), = agro[0].items()
        if len(agro) != 1 or first != start or calendar["CropCalendar"] != template["CropCalendar"]:
            raise ValueError("An agromanagement batch requires a common crop calendar")
        if calendar["StateEvents"]:
            raise ValueError("State-triggered agromanagement needs a separate batch adapter")
        for handler in calendar["TimedEvents"] or []:
            for entry in handler["events_table"]:
                (day, payload), = entry.items()
                arguments = tuple(sorted((k, v) for k, v in payload.items() if k != "amount"))
                token = handler["event_signal"], arguments
                amounts = events[token].setdefault(day, [0.] * len(calendars))
                amounts[member] += payload["amount"]
    template["TimedEvents"] = [dict(event_signal=signal, name=signal, comment="Trial batch",
                                   events_table=[{day: dict(arguments, amount=torch.tensor(values, dtype=torch.float64))}
                                                 for day, values in sorted(days.items())])
                               for (signal, arguments), days in events.items()] or None
    return batched


def setup_backend():
    from diffwofost.physical_models.config import ComputeConfig
    from diffwofost.physical_models.config import Configuration
    from diffwofost.physical_models.crop.partitioning import DVS_Partitioning_N
    from diffwofost.physical_models.crop.nutrients.n_demand_uptake import N_Demand_Uptake
    from diffwofost.physical_models.crop.wofost81 import Wofost81
    from diffwofost.physical_models.engine import Engine
    from diffwofost.physical_models.parameter_providers import ParameterProvider
    from diffwofost.physical_models.soil.soil_wrappers import SoilModuleWrapper_NWLP_MLWB_SNOMIN
    from diffwofost.physical_models.utils import Afgen
    ComputeConfig.set_device("cpu")
    ComputeConfig.set_dtype(torch.float64)

    class CalendarEngine(Engine):
        """Create the field crop on its planting event, after any pre-plant soil days."""
        planting = None
        def __init__(self, config, planting):
            super().__init__(config)
            self.planting = planting

        def _create_crop(self, day):
            if self.crop is None and day == self.planting:
                super()._create_crop(day)

        def _on_CROP_START(self, day, crop_name=None, variety_name=None,
                           crop_start_type=None, crop_end_type=None):
            super()._on_CROP_START(day, crop_name, variety_name, crop_start_type, crop_end_type)
            self._create_crop(day)

    class NAllocation(DVS_Partitioning_N):
        gate = None
        nitrogen_parameters = None
        critical_table = None

        def initialize(self, day, kiosk, parvalues, shape=None, gate=None, nitrogen_parameters=None):
            super().initialize(day, kiosk, parvalues, shape)
            self.gate = gate
            self.nitrogen_parameters = nitrogen_parameters
            self.critical_table = Afgen(parvalues["NMAXLV_TB"])

        def calc_rates(self, day, drv):
            base = super().calc_rates(day, drv)
            k = self.kiosk
            p = self.nitrogen_parameters
            dvs = k["DVS"]
            leaf, stem = k["WLV"], k["WST"]
            critical_fraction = p.NCRIT_FR * self.critical_table(dvs)
            critical = critical_fraction * (leaf + p.NMAXST_FR * stem)
            residual = p.NRESIDLV * leaf + p.NRESIDST * stem
            actual = k["NamountLV"] + k["NamountST"]
            gap = critical - residual
            safe_gap = torch.where(gap > 0, gap, torch.ones_like(gap))
            index = torch.where(gap > 0, ((actual - residual) / safe_gap).clamp(.001, 1.),
                                torch.ones_like(gap))
            share = base.FS + base.FO
            leaf_fraction = torch.where(share > 0, base.FL * self.gate(1. - index, dvs), base.FL)
            multiplier = 1. + (base.FL - leaf_fraction) / torch.where(
                share > 0, share, torch.ones_like(share))
            self._set_partitioning_states(base.FR, leaf_fraction, base.FS * multiplier, base.FO * multiplier)
            self._check_partitioning()
            return self.states.PF

    concentrations = N_Demand_Uptake._maximum_concentrations

    def diff_run(key, gate=None, *, batch=None, tuber_target=None, uptake_ceiling=None,
                 until=None, canopy_only=False, nn_model=None, partitioning_class=None):
        site, year, cultivar, treatment = key
        crop, soil, settings, agro, dates = deepcopy(trial.TRIALS[key])
        if batch is not None:
            if any(member[:3] != key[:3] for member in batch):
                raise ValueError("Batch treatments must share site, year and cultivar")
            agro = batch_agromanagement([trial.TRIALS[member][3] for member in batch])
            crop["TSUM1"] = torch.full((len(batch),), crop["TSUM1"], dtype=torch.float64)
        if uptake_ceiling is not None:
            crop["RNUPTAKEMAX"] = torch.as_tensor(uptake_ceiling, dtype=torch.float64)
        calendar_start, calendar = next(iter(agro[0].items()))
        datespec = calendar["CropCalendar"]
        output = trial.VARIABLES[:2] if canopy_only else [*trial.VARIABLES, "DVS", "FL", "FS", "FO", "RFTRA", "NamountLV"]
        components = None
        if nn_model is not None:
            if partitioning_class is None:
                raise ValueError("A partitioning component is required when nn_model is set")
            components = {"partitioning": {
                "class": partitioning_class,
                "nn_model": nn_model,
                "nitrogen_parameters": trial.PARAMETER_SETS[cultivar],
            }}
        elif gate is not None:
            components = dict(partitioning=dict(
                **{"class": NAllocation}, kwargs=dict(gate=gate,
                                                      nitrogen_parameters=trial.PARAMETER_SETS[cultivar])
            ))
        config = Configuration(CROP=Wofost81, SOIL=SoilModuleWrapper_NWLP_MLWB_SNOMIN,
                               OUTPUT_VARS=output, CROP_COMPONENTS=components)
        engine = CalendarEngine(config, datespec["crop_start_date"])
        def fixed_concentrations(component):
            values = concentrations(component)
            target = torch.as_tensor(tuber_target, dtype=values.NMAXSO.dtype, device=values.NMAXSO.device)
            return values._replace(NMAXSO=target)

        demand = nullcontext() if tuber_target is None else patch.object(
            N_Demand_Uptake, "_maximum_concentrations", fixed_concentrations)
        end = datespec["crop_end_date"] if until is None else until
        with demand:
            engine.setup(ParameterProvider(cropdata=crop, soildata=soil, sitedata=settings),
                         weather_rows(trial.WEATHER[site], calendar_start, end), agro)
            engine.run_till(end)
        return {row["day"]: row for row in engine.get_output()}

    return diff_run


def main(folder):
    trial.initialize(folder, irrigations=("W1", "W2"), uptake_ceiling=None)
    diff_run = setup_backend()
    results = []
    for key in (("Vredepeel", 2019, "Fontane", "W1N0"), ("Lelystad", 2020, "Markies", "W2N2")):
        pcse = trial.simulate((key, "stock", None, trial.response))
        with torch.no_grad():
            diff = diff_run(key)
        dates = trial.TRIALS[key][-1]
        agreement = {}
        for i, var in enumerate(trial.VARIABLES):
            paired = [(float(diff[day][var]) / trial.SCALE[i], pcse[j, i]) for j, day in enumerate(dates)
                      if day in diff and diff[day][var] is not None]
            agreement[var] = max((abs(a - b) for a, b in paired if b == b), default=None)
        strength = torch.tensor(1., dtype=torch.float64, requires_grad=True)

        def mean_canopy(weight):
            result = diff_run(key, lambda s, dvs: torch.exp(-weight * s))
            return torch.stack([result[day]["LAI"] for day in dates if result[day]["LAI"] is not None]).mean()
        loss = mean_canopy(strength)
        gradient = torch.autograd.grad(loss, strength)[0]
        with torch.no_grad():
            step = 1.e-4
            finite_difference = (mean_canopy(strength + step) - mean_canopy(strength - step)) / (2 * step)
        values = dict(key=key, maximum_field_date_difference=agreement, canopy=float(loss.detach()),
                      autograd=float(gradient), finite_difference=float(finite_difference))
        print(values, flush=True)
        results.append(values)
    (HERE / "diffwofost_probe.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    expand = os.path.expanduser
    with tempfile.TemporaryDirectory(prefix="tenden-diff-probe-") as workdir:
        with patch("os.path.expanduser", side_effect=lambda path: workdir if path == "~" else expand(path)):
            main(args.input)
