"""Slide figures that a room can read in a few seconds.

The scoreboards keep every interval. These three drop the intervals and show the pattern:
who removed the mean error, what changes when the question changes, and what shrinkage
looks like in one column. Every number is copied from the saved scoreboard tables.
Nothing is re-scored.

Run from the repository root:

    python -m shared_visualization.examples.make_audience_figures
"""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import gaussian_kde

from shared_visualization import Plot, hidden_values, model_style, register_model
from shared_visualization.style import INK, INK_2, MUTED, PALETTE, SURFACE, finish, in_style, new_figure, source_note

OUT = Path('figures/comparative_plots')
SCOREBOARDS = {
    'relative_improvement': OUT / 'scoreboard_full_seed_0_rate_0.3_rmse.csv',
    'wasserstein_improvement': OUT / 'scoreboard_full_seed_0_rate_0.3_wasserstein.csv',
    'gap_closed': OUT / 'scoreboard_full_seed_0_rate_0.3_gap_closed.csv',
}
RANKS = OUT / 'rank_table_full_seed_0.csv'

# Hardest to easiest for the best method (MICE-RF, RMSE removed).
DATASETS = ('california_housing', 'credit_card', 'gas_turbine', 'superconductivity')
DATASET_LABELS = {
    'california_housing': 'California',
    'credit_card': 'Credit card',
    'gas_turbine': 'Gas turbine',
    'superconductivity': 'Superconductor',
}
BAR_TITLES = {
    'california_housing': 'California — hardest',
    'credit_card': 'Credit card',
    'gas_turbine': 'Gas turbine',
    'superconductivity': 'Superconductor — easiest',
}
LABELS = {
    'MICE-RF': 'MICE-RF',
    'MissForest': 'MissForest',
    'dl_mida': 'MIDA',
    'dae_v2': 'DAE',
    'SoftImpute': 'SoftImpute',
    'iterative': 'Iterative ridge',
    'knn': 'kNN',
    'Sinkhorn': 'Sinkhorn',
    'dl_gain': 'GAIN',
}
# One forest, DAE, and the methods whose order changes with the question.
# MissForest tracks MICE-RF and MIDA tracks DAE; either extra line would hide the others.
SLOPE_METHODS = ('MICE-RF', 'dae_v2', 'iterative', 'knn', 'SoftImpute', 'dl_gain')
SLOPE_METRICS = (
    ('relative_improvement', 'Cell accuracy'),
    ('wasserstein_improvement', 'Column shape'),
    ('gap_closed', 'Prediction'),
)

BLUE = PALETTE[0]
WORSE = PALETTE[7]
CMAP = LinearSegmentedColormap.from_list('removed', ['#f4f3ef', '#c5d9f2', BLUE])


def _scores() -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in SCOREBOARDS.values()]
    table = pd.concat(frames, ignore_index=True)
    table = table[(table['mode'] == 'full') & (table['seed'] == 0) & (np.isclose(table['rate'], 0.3))]
    return table


def _order(ranks: pd.DataFrame) -> list[str]:
    accuracy = ranks[ranks['metric'] == 'relative_improvement'].sort_values(['average_rank', 'method'])
    return [m for m in accuracy['method'] if m in LABELS]


def _note() -> str:
    return source_note(
        DATASETS,
        'Full tables, 30% missing completely at random, seed 0. '
        '0% is column-mean imputation.',
    )


@in_style
def accuracy_bars(scores: pd.DataFrame, order: list[str]) -> Plot:
    """Four panels, shared method order, bar length = share of mean RMSE removed."""
    metric = scores[scores['metric'] == 'relative_improvement']
    figure, axes = new_figure(1, 4)
    rows = []
    y = np.arange(len(order))
    for ax, dataset in zip(axes[0], DATASETS):
        part = metric[metric['dataset'] == dataset].set_index('method')
        values = [float(part.loc[m, 'value']) for m in order]
        colours = [WORSE if v < 0 else BLUE for v in values]
        drawn = [max(v, 0) * 100 for v in values]
        ax.barh(y, drawn, color=colours, height=0.72)
        for i, value in enumerate(values):
            pct = value * 100
            text = f'{pct:.0f}%'
            if value < 0:
                ax.text(1.5, i, text, va='center', ha='left', color=WORSE, fontsize=12)
            else:
                ax.text(pct + 1.5, i, text, va='center', ha='left', color=INK_2, fontsize=12)
            rows.append({'dataset': dataset, 'method': order[i], 'rmse_removed': value})
        ax.set_yticks(y)
        ax.set_yticklabels([LABELS[m] for m in order] if dataset == DATASETS[0] else [])
        ax.set_xlim(0, 118)
        ax.set_ylim(len(order) - 0.6, -0.6)
        ax.set_xlabel('Mean error removed')
        ax.set_title(BAR_TITLES[dataset])
        ax.tick_params(axis='x', labelsize=12)
        ax.set_xticks([0, 50, 100])
        ax.set_xticklabels(['0%', '50%', '100%'])
        for spine in ('top', 'right', 'left'):
            ax.spines[spine].set_visible(False)
    finish(figure, title='Who removed the column-mean error?', note=_note() + ' A red label is worse than the mean.')
    return Plot(figure, pd.DataFrame(rows))


@in_style
def question_heatmap(scores: pd.DataFrame, order: list[str]) -> Plot:
    """Same method order, three questions. Colour is the improvement; the number is printed in the cell."""
    questions = (
        ('relative_improvement', '1  Cell accuracy'),
        ('wasserstein_improvement', '2  Column shape'),
        ('gap_closed', '3  Useful for prediction'),
    )
    figure, axes = new_figure(1, 3)
    rows = []
    for ax, (metric, title) in zip(axes[0], questions):
        part = scores[scores['metric'] == metric]
        grid = np.full((len(order), len(DATASETS)), np.nan)
        for i, method in enumerate(order):
            for j, dataset in enumerate(DATASETS):
                hit = part[(part['method'] == method) & (part['dataset'] == dataset)]
                if len(hit):
                    grid[i, j] = float(hit['value'].iloc[0]) * 100
                    rows.append({'metric': metric, 'dataset': dataset, 'method': method, 'percent': grid[i, j]})
        shown = np.clip(grid, 0, 100)
        shown = np.ma.masked_invalid(shown)
        ax.imshow(shown, cmap=CMAP, vmin=0, vmax=100, aspect='auto')
        ax.set_xticks(range(len(DATASETS)))
        ax.set_xticklabels([DATASET_LABELS[d] for d in DATASETS], fontsize=11)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([LABELS[m] for m in order] if metric == questions[0][0] else [], fontsize=12)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, loc='left', fontsize=14)
        for i in range(len(order)):
            for j in range(len(DATASETS)):
                value = grid[i, j]
                if np.isnan(value):
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color='#eceae4', zorder=2))
                    ax.text(j, i, '—', ha='center', va='center', color=MUTED, fontsize=11)
                elif value < 0:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color='#f6d9d6', zorder=2))
                    ax.text(j, i, f'{value:.0f}', ha='center', va='center', color=WORSE, fontsize=11, zorder=3)
                else:
                    ink = '#ffffff' if value >= 62 else INK
                    ax.text(j, i, f'{value:.0f}', ha='center', va='center', color=ink, fontsize=11, zorder=3)
    finish(
        figure,
        title='The same methods, asked three questions',
        note=_note() + ' Numbers are percent. Pale is close to the mean; blue is much better. '
        'Red is worse than the mean. Gas turbine has no prediction target.',
    )
    return Plot(figure, pd.DataFrame(rows))


@in_style
def rank_slope(ranks: pd.DataFrame) -> Plot:
    """Average rank of the methods whose order changes. Rank 1 is at the top."""
    _register()
    figure, axes = new_figure(1, 1)
    ax = axes[0, 0]
    xs = np.arange(len(SLOPE_METRICS))
    rows = []
    labelled = {0: [], 2: []}
    for method in SLOPE_METHODS:
        ys = []
        for metric, _ in SLOPE_METRICS:
            hit = ranks[(ranks['metric'] == metric) & (ranks['method'] == method)]
            ys.append(float(hit['average_rank'].iloc[0]))
            rows.append({'method': method, 'metric': metric, 'average_rank': ys[-1]})
        style = model_style(method)
        ax.plot(xs, ys, color=style.colour, marker=style.marker, markersize=9, linewidth=2.4, zorder=3)
        labelled[0].append((ys[0], style.label, style.colour))
        labelled[2].append((ys[-1], style.label, style.colour))
    for x, items in labelled.items():
        items.sort()
        placed = []
        for rank, label, colour in items:
            y = rank
            for other in placed:
                if abs(y - other) < 0.85:
                    y = other + 0.85
            placed.append(y)
            ha = 'right' if x == 0 else 'left'
            offset = -0.08 if x == 0 else 0.08
            ax.text(x + offset, y, label, ha=ha, va='center', color=colour, fontsize=13)
    ax.set_xlim(-0.72, 2.72)
    ax.set_ylim(12.6, 0.4)
    ax.set_xticks(xs)
    ax.set_xticklabels([name for _, name in SLOPE_METRICS])
    ax.set_ylabel('Average rank, 1 is best')
    ax.set_yticks([1, 4, 8, 12])
    ax.yaxis.grid(True, color='#e1e0d9')
    ax.set_axisbelow(True)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    finish(
        figure,
        title='Who stays first when the question changes',
        note=_note(),
    )
    return Plot(figure, pd.DataFrame(rows))


@in_style
def bill_densities() -> Plot:
    """Hidden credit-card bill amounts: the truth, a forest, and low-rank shrinkage."""
    cfg = Path('data/processed/credit_card/full/rate_0.3_seed_0')
    out = Path('data/output/credit_card/full/rate_0.3_seed_0')
    truth, imputed = hidden_values(
        cfg / 'X_cleaned_standardized.csv',
        cfg / 'mask_eval.csv',
        {
            'mean': cfg / 'X_mean_baseline.csv',
            'MICE-RF': out / 'MICE-RF/initial/predictions.csv',
            'SoftImpute': out / 'SoftImpute/initial/predictions.csv',
        },
        column='BILL_AMT1',
    )
    _register()
    low, high = np.quantile(truth, [0.01, 0.99])
    pad = 0.08 * (high - low)
    grid = np.linspace(low - pad, high + pad, 400)
    mean_value = float(np.mean(imputed['mean']))
    figure, axes = new_figure(1, 2)
    panels = (
        ('MICE-RF', 'The forest follows the skew'),
        ('SoftImpute', 'Shrinkage piles up in the middle'),
    )
    rows = []
    truth_density = gaussian_kde(truth)(grid)
    for ax, (method, subtitle) in zip(axes[0], panels):
        style = model_style(method)
        density = gaussian_kde(imputed[method])(grid)
        ax.fill_between(grid, truth_density, color=INK, alpha=0.08, linewidth=0)
        ax.plot(grid, truth_density, color=INK, linewidth=2.2, label='True hidden values')
        ax.fill_between(grid, density, color=style.colour, alpha=0.28, linewidth=0)
        ax.plot(grid, density, color=style.colour, linewidth=2.2, label=style.label)
        ax.axvline(mean_value, color=MUTED, linewidth=1.6, linestyle=(0, (2, 2)))
        ax.set_xlim(grid[0], grid[-1])
        ax.set_ylim(0, None)
        ax.set_yticks([])
        ax.set_xlabel('Standardised bill amount')
        ax.set_title(subtitle, loc='left', fontsize=14)
        ax.legend(loc='upper right', fontsize=12)
        for spine in ('top', 'right', 'left'):
            ax.spines[spine].set_visible(False)
        for name, values in (('truth', truth), (method, imputed[method])):
            rows.append({
                'series': name, 'mean': float(np.mean(values)), 'std': float(np.std(values)),
                'n': int(len(values)),
            })
    axes[0, 0].text(
        mean_value, axes[0, 0].get_ylim()[1] * 0.55, '  mean guess\n  (one value)',
        color=MUTED, fontsize=11, va='center',
    )
    finish(
        figure,
        title='One credit-card column, BILL_AMT1, hidden cells only',
        note=source_note(
            ('credit_card',),
            'Curves are densities of the hidden cells, standardised. The dashed line is mean imputation: '
            'every guess is the column mean.',
        ),
    )
    return Plot(figure, pd.DataFrame(rows))


def _register() -> None:
    register_model('SoftImpute', label='SoftImpute', family='traditional', colour=PALETTE[7], marker='h')
    register_model('dae_v2', label='DAE', family='deep learning', colour=PALETTE[4], marker='^')
    register_model('dl_gain', label='GAIN', family='deep learning', colour=PALETTE[6], marker='<')


def main() -> None:
    _register()
    scores = _scores()
    ranks = pd.read_csv(RANKS)
    order = _order(ranks)
    jobs = (
        (accuracy_bars(scores, order), OUT / 'audience_who_removed_the_error'),
        (question_heatmap(scores, order), OUT / 'audience_three_questions'),
        (rank_slope(ranks), OUT / 'audience_rank_slope'),
        (bill_densities(), OUT / 'audience_bill_amount_shape'),
    )
    for plot, path in jobs:
        saved = plot.save(path)
        plot.close()
        print('Saved', ', '.join(p.name for p in saved))


if __name__ == '__main__':
    main()
