"""Fig. 2 and Table I of the paper from the RADIal results: the 1,386 cubes of the four official test recordings.

PPO, uniform allocation, AdaRadar and the zero-filled reference come from the test run, in which AdaRadar codes every cube first and
its rate is the budget of the other methods. Learned ECDQ, BAQ and the earlier policy of Section V-B come from the reference run on
the same cubes. AdaRadar is in both runs, and its rows must agree cube by cube. Reads result tables only, no data and no GPU.

python -B tools/paper_figures_radial.py [--run results/runs/radial_test] [--references results/runs/radial_test_references] [--out outputs/figures_radial]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RED, BLUE, GREEN, BLACK = '#C00000', '#0033B5', '#1a7f37', 'black'
TAGS = ('0p46', '0p82', '1p45', '2p11', '3p63', '4p73')
ADARADAR = [f'adaradar_{ratio}_s4' for ratio in ('r50', 'r25', 'r12p57', 'r8', 'r4', 'r2')]
SERIES = dict(PPO=[f'ppo_{tag}' for tag in TAGS], Uniform=[f'uniform_{tag}' for tag in TAGS], AdaRadar=ADARADAR, PPO_coded=[f'ppo_coded_{tag}' for tag in TAGS], PPO_unmatched=[f'ppo_unmatched_{tag}' for tag in TAGS],
              AdaRadar_feedback=['adaradar_adaptive_official_s4', 'adaradar_adaptive_own_s4'], PPO_feedback=['ppo_fb_official', 'ppo_fb_own'], Zero_filled=['zero_filled'])
REFERENCES = dict(Earlier_PPO=[f'earlier_ppo_{tag}' for tag in TAGS], Learned_ECDQ=[f'ecdq_{tag}' for tag in ('0p46', '0p82', '1p00', '1p45', '2p00', '2p11', 'b2', 'b1p5', 'b1')], BAQ=['baq_1bit', 'baq_2bit', 'baq_3bit'])
ADAPTIVE_RATE = ('ecdq_b2', 'ecdq_b1p5', 'ecdq_b1')  # above 3 bpcs Learned ECDQ uses the adaptive coder of the paper's codec
SAME = ('bpcs', 'labels_lost', 'labels_detected_original', 'a1_lost_robust', 'a1_original_robust', 'a1_new_robust', 'rd_rmse_db')
PANELS = (('labels', 'Labels preserved (%)', (90, 100.5)), ('robust', 'Robust CFAR detections kept (%)', (0, 104)), ('false', 'Robust false peaks per map', None))
STYLES = dict(PPO=dict(color=RED, ls='-', marker='o', ms=4, zorder=7, label='PPO'),
              AdaRadar=dict(color=BLUE, ls='--', marker='s', mfc='white', ms=3.6, zorder=6, label='AdaRadar'),
              Learned_ECDQ=dict(color=GREEN, ls='-.', marker='D', mfc='white', ms=3.2, zorder=5, label='Learned ECDQ'),
              BAQ=dict(color=BLACK, ls=':', marker='^', mfc='white', ms=4, zorder=4, label='BAQ'))
XLIM, XTICKS, COMPRESSION = (.4, 7), [.5, 1, 2, 3, 4, 6], [5, 8, 16, 32, 64, 100]


def read(path):
    """A result table, stored as .csv or as .csv.gz."""
    return pd.read_csv(path if path.is_file() else path.with_name(path.name+'.gz'), low_memory=False)


def load(run, references):
    frame, other = read(run/'test/RESULTS_BY_CUBE.csv'), read(references/'official/RESULTS_BY_CUBE.csv')
    high = other.method.isin(ADAPTIVE_RATE)
    other.loc[high, 'bpcs'] = other.loc[high, 'bpcs_kt']
    earlier = other.method.str.startswith('ppo_')
    other.loc[earlier, 'method'] = 'earlier_'+other.loc[earlier, 'method']
    return frame, other


def agreement(frame, other):
    """AdaRadar of both runs, cube by cube."""
    a, b = (f.loc[f.method.isin(ADARADAR)].set_index(['record_name', 'method']).sort_index() for f in (frame, other))
    if not a.index.equals(b.index):
        return dict(same_cubes=False)
    largest = {name: float((a[name].astype(float)-b[name].astype(float)).abs().max()) for name in SAME}
    return dict(same_cubes=True, cubes=int(frame.record_name.nunique()), largest_difference=largest, agrees=max(largest.values()) < 1e-6)


def score(g):
    """Means over all cubes of one method; counts are pooled over cubes."""
    share = lambda lost, total: 100*(1-g[lost].sum()/g[total].sum())
    return pd.Series(dict(cubes=g.record_name.nunique(), recordings=g.scene_name.nunique(), bpcs=g.bpcs.mean(), coded=g.bpcs_coded.mean() if 'bpcs_coded' in g else np.nan,
                          labels=share('labels_lost', 'labels_detected_original'), labels_lost=g.labels_lost.sum(), labels_detected=g.labels_detected_original.sum(),
                          robust=share('a1_lost_robust', 'a1_original_robust'), robust_original=g.a1_original_robust.sum(), false=g.a1_new_robust.mean(), rd=g.rd_rmse_db.mean(),
                          robust_os=share('os_a1_lost_robust', 'os_a1_original_robust'), false_os=g.os_a1_new_robust.mean(),
                          robust_a01=share('a01_lost_robust', 'a01_original_robust'), false_a01=g.a01_new_robust.mean(), score_change=g.a1_score_change_db_mean.mean()), dtype=float)


def scores(frame, series):
    return pd.DataFrame([pd.concat((pd.Series(dict(system=system, method=name)), score(frame.loc[frame.method.eq(name)]))) for system, names in series.items() for name in names if frame.method.eq(name).any()])


def network(run, references, table):
    """mAP, mAR and F1 of the frozen FFTRadNet with its official weights and with AdaRadar's retrained weights."""
    parts = [read(run/'test/PERCEPTION_SUMMARY.csv'), read(references/'official/PERCEPTION_SUMMARY.csv')]
    seen = pd.concat([p.loc[p.subset.eq('all')] for p in parts]).drop_duplicates('method').set_index('method')
    for suffix, label in (('', 'official'), ('@adaradar_weights', 'adaradar')):
        for key in ('mAP', 'mAR', 'F1'):
            table[f'{key}_{label}'] = [100*seen.loc[m+suffix, key] if m+suffix in seen.index else np.nan for m in table.method]
    original = {f'{key}_{label}': 100*seen.loc['original'+suffix, key] for suffix, label in (('', 'official'), ('@adaradar_weights', 'adaradar')) for key in ('mAP', 'mAR', 'F1')}
    return table, original


def axes_setup(ax, ylabel):
    ax.set_xscale('log')
    ax.set_xlim(*XLIM)
    ax.xaxis.set_major_locator(FixedLocator(XTICKS))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_xlabel('Bit rate (bits per complex sample)')
    ax.set_ylabel(ylabel)
    ax.grid(True, which='major', lw=.4, alpha=.35)
    ax.tick_params(direction='in', which='both', top=False)
    twin = ax.twiny()
    twin.set_xscale('log')
    twin.set_xlim(ax.get_xlim())
    twin.xaxis.set_major_locator(FixedLocator([32/r for r in COMPRESSION if XLIM[0] <= 32/r <= XLIM[1]]))
    twin.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{32/v:g}\u00d7'))
    twin.xaxis.set_minor_locator(FixedLocator([]))
    twin.set_xlabel('Compression ratio vs raw ADC (32 bpcs)', labelpad=3)
    twin.tick_params(direction='in', labelsize=7)


def draw(table, path):
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 6, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'axes.linewidth': .6, 'lines.linewidth': 1.2, 'lines.markersize': 4, 'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.0), constrained_layout=True)
    for ax, (key, label, limits), tag, place in zip(axes, PANELS, 'abc', ((.02, .12), (.02, .97), (.86, .97))):
        ax.axhline(0 if key == 'false' else 100, color=BLACK, ls=(0, (1, 1.5)), lw=.8, label='Original')
        for system, style in STYLES.items():
            line = table.loc[table.system.eq(system)].sort_values('bpcs')
            ax.plot(line.bpcs, line[key], lw=1.2, **style)
        axes_setup(ax, label)
        if key == 'false':
            ax.set_yscale('symlog', linthresh=.1)
            ax.set_yticks([0, .1, 1, 10, 100], ['0', '0.1', '1', '10', '100'])
            ax.set_yticks([], minor=True)
            ax.set_ylim(-.02, 400)
        else:
            ax.set_ylim(*limits)
        ax.text(*place, f'({tag})', transform=ax.transAxes, va='top', fontsize=8, bbox=dict(fc='white', ec='none', pad=.5, alpha=.8))
    axes[0].legend(loc='lower right', frameon=True, framealpha=.92, edgecolor='0.7', borderpad=.3, handlelength=2.2, labelspacing=.25)
    fig.savefig(f'{path}.pdf')
    fig.savefig(f'{path}.png', dpi=300)
    plt.close(fig)


def latex(table, original):
    """Table I grouped by rate: at each rate PPO, uniform allocation and AdaRadar; then the other references."""
    index = table.set_index('method')
    number = lambda value, digits: '--' if not np.isfinite(value) else f'{value:.{digits}f}'

    def row(name, method):
        r = index.loc[method]
        return f"{name} &{r.bpcs:.2f}&{number(r.labels, 1)}&{number(r.robust, 1)}&{number(r['false'], 2 if r['false'] < 9.995 else 1)}&{number(r.rd, 2)}&{number(r.mAP_official, 1)}&{number(r.F1_official, 1)}\\\\"

    lines = [f"Original &32.00&100.0&100.0&0&0&{original['mAP_official']:.1f}&{original['F1_official']:.1f}\\\\", '\\hline']
    for tag, ada in zip(TAGS, ADARADAR):
        lines += [row('PPO', f'ppo_{tag}'), row('Uniform', f'uniform_{tag}'), row('AdaRadar', ada), '\\hline']
    lines += [row('Learned ECDQ', 'ecdq_1p45'), row('', 'ecdq_2p11'), row('', 'ecdq_b1p5'), '\\hline', row('BAQ', 'baq_1bit'), row('', 'baq_2bit'), '\\hline', row('Zero-filled', 'zero_filled'), '\\hline']
    strut = r'\rule{0pt}{6.4pt}'  # keeps the tight rows clear of the rules
    return '\n'.join(strut+line if i == 0 or lines[i-1] == '\\hline' else line for i, line in enumerate(lines))+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, default=ROOT/'results/runs/radial_test')
    parser.add_argument('--references', type=Path, default=ROOT/'results/runs/radial_test_references')
    parser.add_argument('--out', type=Path, default=ROOT/'outputs/figures_radial')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frame, other = load(args.run, args.references)
    same = agreement(frame, other)
    print('AdaRadar in both runs:', json.dumps(same))
    if not same.get('agrees'):
        raise ValueError('AdaRadar differs between the two runs, so their rows must not share a table.')
    table = pd.concat((scores(frame, SERIES), scores(other, REFERENCES)), ignore_index=True)
    table, original = network(args.run, args.references, table)
    table.to_csv(args.out/'TABLE_RADIAL.csv', index=False)
    draw(table, args.out/'fig_rate_sweep_preservation')
    (args.out/'table_radial_rows.tex').write_text(latex(table, original), encoding='utf-8', newline='\n')
    with pd.option_context('display.width', 200, 'display.max_columns', 40, 'display.max_rows', 80):
        print('FFTRadNet without compression:', {k: round(v, 1) for k, v in original.items()})
        print(table[['system', 'method', 'bpcs', 'labels', 'robust', 'false', 'rd', 'mAP_official', 'F1_official']].round(3).to_string(index=False))
    print('written to', args.out)


if __name__ == '__main__':
    main()
