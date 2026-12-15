"""Run batched diffWOFOST trajectories for the potato case study."""
from collections import defaultdict
from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
from unittest.mock import patch

import torch

from . import experiment as trial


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
    from diffwofost.physical_models.crop.nutrients.n_demand_uptake import N_Demand_Uptake
    from diffwofost.physical_models.crop.wofost81 import Wofost81
    from diffwofost.physical_models.engine import Engine
    from diffwofost.physical_models.parameter_providers import ParameterProvider
    from diffwofost.physical_models.soil.soil_wrappers import SoilModuleWrapper_NWLP_MLWB_SNOMIN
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

    concentrations = N_Demand_Uptake._maximum_concentrations

    def diff_run(key, *, batch=None, tuber_target=None, uptake_ceiling=None,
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
