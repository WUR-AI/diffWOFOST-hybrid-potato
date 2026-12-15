"""Load the Ten Den trial inputs used by the potato case study."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text())

VARIABLES = ["WLV", "LAI", "WSO", "NamountSO"]
SCALE = np.array([1000., 1., 1000., 1.])
KEY = ["site", "year", "cultivar", "treatment"]


def initialize(folder, irrigations=("W2",), uptake_ceiling: float | None = 7.2):
    global WEATHER, TRIALS, PARAMETER_SETS
    import pcse
    from pcse.input import ExcelWeatherDataProvider
    from pcse.util import Afgen

    if pcse.__version__ not in {"6.1.0", "6.1.1"}:
        raise RuntimeError("The case study requires PCSE 6.1.0 or 6.1.1")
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
