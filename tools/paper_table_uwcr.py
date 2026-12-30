"""Table II of the paper from the UWCR results: rates as column groups, methods as rows. Reads result tables only, no data and no GPU.

Labels and Robust in percent, False per map. The rate above each group is AdaRadar's mean rate, which is the budget of the other
methods on every frame. BAQ has its own rates and a block of its own; the zero-filled row gives its rate in the first group and its
scores in the second.

python -B tools/paper_table_uwcr.py [--run results/runs/uwcr_test] [--out outputs/table_uwcr]
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GROUP = (('PPO', 'ppo_{}'), ('Uniform', 'uniform_{}'), ('AdaRadar', 'adaradar_{}'), ('Learned ECDQ', 'ecdq_uwcr_{}'))
BLOCKS = (('r50', 'r25', 'r12p57'), ('r8', 'r4', 'r2'))
STRUT = r'\rule{0pt}{6.4pt}'


def rows(table):
    index = table.set_index('method')

    def cells(method):
        r = index.loc[method]
        false = f"{r['false']:.2f}" if r['false'] < 9.995 else f"{r['false']:.1f}"
        return f'{r.labels:.1f}&{r.robust:.1f}&{false}'

    def head(methods):
        return STRUT+'$R$'+''.join(f"&\\multicolumn{{3}}{{c}}{{{index.loc[m].bpcs:.2f}\\,bpcs}}" for m in methods)+'\\\\'

    lines = []
    for block in BLOCKS:
        lines += ['\\hline', head(['adaradar_'+tag for tag in block]), '\\hline']
        lines += [(STRUT if i == 0 else '')+name+''.join('&'+cells(method.format(tag)) for tag in block)+'\\\\' for i, (name, method) in enumerate(GROUP)]
    baq = [f'baq_{bits}bit' for bits in (1, 2, 3)]
    lines += ['\\hline', head(baq), '\\hline', STRUT+'BAQ'+''.join('&'+cells(m) for m in baq)+'\\\\', '\\hline']
    lines += [STRUT+f"Zero-filled&\\multicolumn{{3}}{{c}}{{{index.loc['zero_filled'].bpcs:.2f}\\,bpcs}}&{cells('zero_filled')}&&&\\\\", '\\hline']
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, default=ROOT/'results/runs/uwcr_test')
    parser.add_argument('--out', type=Path, default=ROOT/'outputs/table_uwcr')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(args.run/'test/EQUAL_RATES.csv')
    table.to_csv(args.out/'TABLE_UWCR.csv', index=False)
    text = rows(table)
    (args.out/'table_uwcr_rows.tex').write_text(text, encoding='utf-8', newline='\n')
    print(text)


if __name__ == '__main__':
    main()
