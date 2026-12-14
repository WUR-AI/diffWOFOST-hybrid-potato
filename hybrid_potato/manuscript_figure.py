"""Draw the three data panels from replay outputs."""
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .manuscript import LEARNED, LSTM, WOFOST


def figure3(predictions, daily, multipliers, stress):
    rates = ["N0", "N1", "N2"]
    models = [WOFOST, LEARNED, LSTM]
    colors = dict(zip(rates, ["#a95820", "#027b76", "#244273"]))
    styles = dict(zip(models, ["--", "-", ":"]))
    joint = predictions.loc[predictions.model.eq(LEARNED)]
    field = joint.query('site == "Lelystad" and cultivar == "Fontane" and irrigation == "W2"')
    stock_harvest = predictions.loc[predictions.model.eq(WOFOST) & predictions.harvest]
    joint_harvest = joint.loc[joint.harvest]
    with plt.rc_context({'font.size': 8.5, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#aab4bd', 'grid.color': '#e5e9ec', 'grid.linewidth': .6}):
        fig = plt.figure(figsize=(10.2, 3.35))
        gs = fig.add_gridspec(2, 3, left=.065, right=.985, bottom=.22, top=.91, wspace=.37,
                              hspace=.11, width_ratios=(1, 1.65, 1.1), height_ratios=(5, 1.25))
        b = fig.add_subplot(gs[0, 0])
        density = fig.add_subplot(gs[1, 0], sharex=b)
        c = fig.add_subplot(gs[:, 1])
        d = fig.add_subplot(gs[:, 2])
        for ax, title in zip((b, c, d), ('B  Learned stress response', 'C  LAI through season', 'D  Tuber DM at harvest')):
            ax.set_title(title, loc='left', fontweight='bold', pad=6)
            ax.grid(axis='y', zorder=0)
            ax.set_axisbelow(True)

        b.axvspan(stress.max(), 1, facecolor='#e5e9ec', zorder=0)
        b.plot(multipliers.stress, multipliers.leaf, color=colors['N1'], lw=2, label='Leaves')
        b.plot(multipliers.stress, multipliers.stem, color=colors['N2'], ls='--', lw=2, label='Stems')
        b.set(xlim=(0, 1), ylim=(0, 1.05), xticks=[0, .5, 1], ylabel='Allocation multiplier')
        b.tick_params(axis='x', labelbottom=False, bottom=False)
        b.legend(loc='upper right', frameon=False, fontsize=7.5)
        density.hist(stress, bins=np.linspace(0, 1, 21), color='#aeb8bf', rwidth=.94)
        density.set(xlabel='N stress', yticks=[])
        density.text(.97, .92, '2019 fitting days', transform=density.transAxes, ha='right', va='top', fontsize=7)

        for rate in rates:
            color = colors[rate]
            for model in models:
                series = daily.loc[daily.model.eq(model) & daily.nitrogen.eq(rate)].groupby('date').lai.mean()
                c.plot(series.index, series, color=color, ls=styles[model],
                       lw=1.55 if model != WOFOST else 1.1, alpha=.62 if model == WOFOST else .96)
            obs = field.loc[field.nitrogen.eq(rate)].dropna(subset='LAI_observed')
            c.scatter(obs.date, obs.LAI_observed, color=color, s=17, zorder=4, edgecolor='white', linewidth=.35)
        c.set(xlabel='2020 · Fontane, Lelystad, W2', ylabel='LAI (m²/m²)', ylim=(0, 6.1),
              xlim=(pd.Timestamp('2020-06-01'), pd.Timestamp('2020-09-20')))
        c.xaxis.set_major_locator(mdates.MonthLocator())
        c.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
        c.legend(handles=[Line2D([0], [0], color=colors[rate], lw=2, label=rate) for rate in rates],
                 frameon=False, loc='upper left', ncol=3, handlelength=1, columnspacing=.7)

        x = np.arange(3)
        width = .245
        for offset, frame, column, color, label in [
            (-width, joint_harvest, 'WSO_observed', '#232a30', 'Field'),
            (0, stock_harvest, 'WSO_predicted', '#aeb8bf', 'WOFOST'),
            (width, joint_harvest, 'WSO_predicted', colors['N1'], LEARNED),
        ]:
            values = frame.groupby('nitrogen')[column].mean().reindex(rates)
            d.bar(x + offset, values, width, color=color, label=label, zorder=2)
        d.set(xlabel='Nitrogen rate', ylabel='Tuber dry matter (t/ha)', xticks=x, xticklabels=rates,
              ylim=(0, 24), yticks=[0, 5, 10, 15, 20])
        d.legend(frameon=False, loc='upper left', fontsize=7, ncol=1, handlelength=1)
        fig.legend(handles=[Line2D([0], [0], color='#3f4950', ls=styles[m], label=m) for m in models] +
                   [Line2D([0], [0], color='#3f4950', ls='', marker='o', label='Field LAI')],
                   loc='lower center', bbox_to_anchor=(.50, .015), ncol=4, frameon=False)
    return fig
