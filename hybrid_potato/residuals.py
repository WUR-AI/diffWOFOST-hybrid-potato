"""Level and nitrogen-gap residuals for the 2019 leaf-allocation fit."""
import numpy as np


class CanopyResiduals:
    """Compare levels and within-group N2–N0 responses, each relative to stock."""

    def __init__(self, design, stock):
        self.design = design
        self.valid = np.isfinite(design.observed[:, :2]) & design.through_peak[:, None]
        self.pairs = [self.valid[design.n0, i] & self.valid[design.n2, i] for i in range(2)]
        self.groups = [
            design.frame.iloc[design.n2[pairs]][design.group_keys].groupby(design.group_keys).indices
            for pairs in self.pairs
        ]
        self.scales = [np.linalg.norm(part) for part in self.parts(stock)]
        if min(self.scales) <= 0:
            raise ValueError("Each stock canopy error must be positive")

    def parts(self, prediction):
        errors = prediction[:, :2] - self.design.observed[:, :2]
        for i in range(2):
            yield errors[self.valid[:, i], i]
            pairs = self.pairs[i]
            response_errors = errors[self.design.n2[pairs], i] - errors[self.design.n0[pairs], i]
            yield np.array([response_errors[index].mean() for index in self.groups[i].values()])

    def __call__(self, prediction):
        return np.concatenate([
            part / (2 * scale) for part, scale in zip(self.parts(prediction), self.scales)
        ])
