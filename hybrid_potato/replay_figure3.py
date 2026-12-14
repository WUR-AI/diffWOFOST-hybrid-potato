"""Generate the manuscript scores and Figure 3 data panels from saved fits."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib as mpl

from .manuscript import harvest_response, replay, scores
from .manuscript_figure import figure3


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="Replay an optional newly fitted allocation checkpoint.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    print("Replaying daily WOFOST and LSTM simulations on CPU...", flush=True)
    predictions, daily, multipliers, stress = replay(args.root, args.weights)
    errors = scores(predictions)
    response = harvest_response(predictions)
    predictions.to_csv(args.output / "2020_matched.csv", index=False)
    errors.to_csv(args.output / "2020_errors_by_stratum_and_seed.csv", index=False)
    response.to_csv(args.output / "2020_harvest_n2_minus_n0.csv")
    figure = figure3(predictions, daily, multipliers, stress)
    with mpl.rc_context({"pdf.fonttype": 42}):
        figure.savefig(args.output / "figure3_bcd.pdf", facecolor="white")
    figure.savefig(args.output / "figure3_bcd.png", dpi=160, facecolor="white")
    headline = errors.query("stratum == 'overall'").groupby(["model", "variable"])["rmse"].mean()
    print(headline.round(3).to_string())
    print(f"\nOutputs saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
