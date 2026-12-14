"""Apply the published allocation network to one Fontane development stage.

The network and ``partition`` live in ``hybrid_potato.manuscript``. This script
only loads the saved weights and shows what that rule does to the stock
allocation table. It does not refit the model.
"""
from pathlib import Path
import os
import sys

# Colab sets an inline backend that this standalone interpreter does not provide.
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo))

from hybrid_potato.manuscript import ShootAllocationNetwork

network = ShootAllocationNetwork()
network.load_state_dict(torch.load(
    repo / "results/manuscript/roots_and_tubers.pt", weights_only=True, map_location="cpu"))
network.eval()

fontane = yaml.safe_load((repo / "data/crop/potato.yaml").read_text())
fontane = fontane["CropParameters"]["Varieties"]["Fontane"]


def knots(name):
    pairs = fontane[name][0]
    return np.asarray(pairs[0::2], float), np.asarray(pairs[1::2], float)


dvs = 1.1
order = ("FRTB", "FLTB", "FSTB", "FOTB")
fractions = {name: float(np.interp(dvs, *knots(name))) for name in order}
stress = torch.linspace(0, 1, 201, dtype=torch.float64)
with torch.no_grad():
    leaf_m, stem_m = network(stress).unbind(-1)
    root_share, leaf, stem, tuber = network.partition(
        tuple(torch.full_like(stress, fractions[name]) for name in order), stress)
shoot = 1.0 - root_share
whole = {
    "Roots": root_share,
    "Leaves": shoot * leaf,
    "Stems": shoot * stem,
    "Tubers": shoot * tuber,
}
if not torch.allclose(sum(whole.values()), torch.ones_like(stress), atol=1e-8):
    raise RuntimeError("Rewritten fractions do not sum to 1")

print(
    f"Fontane at DVS {dvs:.1f}: roots receive {fractions['FRTB']:.3f} of new growth. "
    f"Of the shoot, leaves receive {fractions['FLTB']:.2f}, "
    f"stems {fractions['FSTB']:.2f} and tubers {fractions['FOTB']:.2f}."
)
print(f"Multipliers at zero stress: leaves {leaf_m[0].item():.3f}, stems {stem_m[0].item():.3f}.")

colors = {"Roots": "#6b7280", "Leaves": "#027b76", "Stems": "#244273", "Tubers": "#a95820"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.35), constrained_layout=True)
x = stress.numpy()
axes[0].plot(x, leaf_m.numpy(), color=colors["Leaves"], lw=2, label="Leaves")
axes[0].plot(x, stem_m.numpy(), color=colors["Stems"], lw=2, ls="--", label="Stems")
axes[0].set(xlim=(0, 1), ylim=(0, 1.05), xlabel="Shoot nitrogen stress", ylabel="Multiplier")
axes[0].set_title("Learned multipliers", loc="left", fontweight="bold")
axes[0].legend(frameon=False, loc="upper right")
for name, series in whole.items():
    axes[1].plot(x, series.numpy(), color=colors[name], lw=2, label=name)
axes[1].set(xlim=(0, 1), ylim=(0, 0.85), xlabel="Shoot nitrogen stress", ylabel="Fraction of new growth")
axes[1].set_title("Fontane at DVS 1.1", loc="left", fontweight="bold")
axes[1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.55))
output = repo / "results/manuscript_replay"
output.mkdir(parents=True, exist_ok=True)
fig.savefig(output / "learned_rule.png", dpi=140, bbox_inches="tight")

errors = pd.read_csv(repo / "results/manuscript/2020_errors_by_stratum_and_seed.csv")
harvest = pd.read_csv(repo / "results/manuscript/2020_harvest_n2_minus_n0.csv")
models = ("WOFOST", "WOFOST + learned allocation", "LSTM")


def overall_rmse(model):
    rows = errors[(errors.stratum == "overall") & (errors.variable == "LAI") & (errors.model == model)]
    return float(rows.rmse.mean())


print("\n2020 LAI RMSE through the N2 canopy peak (m2/m2)")
for model in models:
    print(f"  {model:<32} {overall_rmse(model):.2f}")
print("\n2020 mean harvest N2-N0 tuber dry matter (t/ha)")
print(f"  {'Field':<32} {float(harvest.WSO_observed.iloc[0]):.2f}")
for model in models:
    value = float(harvest.loc[harvest.model.eq(model), "WSO_predicted"].mean())
    print(f"  {model:<32} {value:.2f}")
