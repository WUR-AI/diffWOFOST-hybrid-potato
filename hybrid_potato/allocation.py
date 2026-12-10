"""Nitrogen-sensitive leaf allocation for the Ten Den potato case study.

``LeafAllocationMLP`` maps shoot nitrogen stress to a multiplier on the stock
leaf share. ``LeafAllocation`` is the WOFOST partitioning component that calls
that network on every simulated day. The engine receives the pair through
``CROP_COMPONENTS``, the same way ``NNStressFactor`` receives ``StressNN``.
"""

from argparse import ArgumentParser
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch
from pcse.traitlets import Instance
from torch import nn

from diffwofost.physical_models.crop.partitioning import DVS_Partitioning_N
from diffwofost.physical_models.utils import Afgen


class LeafAllocationMLP(nn.Module):
    """Predict a multiplier on the stock leaf share from shoot nitrogen stress."""

    names = ("N_free",)
    unpenalized = ()

    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(1, 8, dtype=torch.float64)
        self.out = nn.Linear(8, 1, dtype=torch.float64)
        with torch.no_grad():
            self.hidden.weight.normal_(0, 0.3)
            self.hidden.bias.zero_()
            self.out.weight.zero_()
            self.out.bias.zero_()

    def forward(self, stress):
        hidden = torch.tanh(self.hidden(stress.unsqueeze(-1)))
        log_multiplier = self.out(hidden).squeeze(-1)
        return torch.exp(log_multiplier.clamp(-3.5, 0.6))

    def relative_multiplier(self, stress):
        """Re-anchor the fitted response to the stock leaf share at zero stress."""
        return self(stress) / self(torch.zeros_like(stress))

    def for_simulation(self, members, with_stock):
        """Wrap this network for one batched crop run.

        The first ``members`` stress values use the learned multiplier. Any
        remaining values are a stock comparison and keep a multiplier of 1.
        """
        return BatchedLeafAllocation(self, members, with_stock)


class BatchedLeafAllocation(nn.Module):
    """Call ``LeafAllocationMLP`` inside a run that also contains stock plots."""

    def __init__(self, model, members, with_stock):
        super().__init__()
        self.model = model
        self.members = members
        self.with_stock = with_stock

    def forward(self, stress):
        learned = self.model(stress[: self.members])
        if self.with_stock:
            return torch.cat((learned, torch.ones_like(stress[self.members :])))
        return learned


class LeafAllocation(DVS_Partitioning_N):
    """Stock development-stage partitioning with a learned leaf-share multiplier.

    The parent supplies ``FR``, ``FL``, ``FS`` and ``FO``. This component
    multiplies the leaf fraction by ``nn_model(stress)`` and pushes the
    remainder onto stem and storage, keeping the four fractions summing to 1.
    """

    nn_model = Instance(torch.nn.Module)
    # None until initialize(); the class attribute must exist so PCSE allows assignment.
    nitrogen_parameters: SimpleNamespace | None = None
    critical_table: Afgen | None = None

    def initialize(self, day, kiosk, parvalues, nn_model, nitrogen_parameters, shape=None):
        super().initialize(day, kiosk, parvalues, shape)
        self.nn_model = nn_model
        self.nitrogen_parameters = nitrogen_parameters
        self.critical_table = Afgen(parvalues["NMAXLV_TB"])

    def calc_rates(self, day, drv):
        base = super().calc_rates(day, drv)
        kiosk = self.kiosk
        parameters = self.nitrogen_parameters
        critical_table = self.critical_table
        assert parameters is not None and critical_table is not None
        development = kiosk["DVS"]
        leaf, stem = kiosk["WLV"], kiosk["WST"]
        critical_fraction = parameters.NCRIT_FR * critical_table(development)
        critical = critical_fraction * (leaf + parameters.NMAXST_FR * stem)
        residual = parameters.NRESIDLV * leaf + parameters.NRESIDST * stem
        actual = kiosk["NamountLV"] + kiosk["NamountST"]
        gap = critical - residual
        safe_gap = torch.where(gap > 0, gap, torch.ones_like(gap))
        index = torch.where(
            gap > 0,
            ((actual - residual) / safe_gap).clamp(0.001, 1.0),
            torch.ones_like(gap),
        )
        share = base.FS + base.FO
        leaf_fraction = torch.where(share > 0, base.FL * self.nn_model(1.0 - index), base.FL)
        remainder = 1.0 + (base.FL - leaf_fraction) / torch.where(share > 0, share, torch.ones_like(share))
        self._set_partitioning_states(base.FR, leaf_fraction, base.FS * remainder, base.FO * remainder)
        self._check_partitioning()
        return self.states.PF


def fit_allocation(inputs, output, workers, evaluations, seed):
    """Fit the network through diffWOFOST on 2019 data and score it on 2020."""
    from . import train as diff_train

    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    expand = os.path.expanduser
    with tempfile.TemporaryDirectory(prefix="tenden-allocation-fit-") as home:
        with patch("os.path.expanduser", side_effect=lambda path: home if path == "~" else expand(path)):
            # The loss uses early LAI and leaf mass levels plus paired N2–N0 responses.
            # L-BFGS-B receives gradients through LeafAllocation.calc_rates.
            diff_train.run(inputs, "alternative", workers, evaluations, output_dir=output)


if __name__ == "__main__":
    from .paths import DATA, RESULTS

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=RESULTS / "allocation_refit")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--evaluations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    fit_allocation(args.inputs, args.output, args.workers, args.evaluations, args.seed)
