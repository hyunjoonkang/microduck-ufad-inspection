"""Render presentation-style figures from computed evaluation results, never constants."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def plot(results: Path, out: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    if out.exists():
        raise FileExistsError(out)
    report = json.loads(results.read_text())
    rows = report['rows']
    if not rows:
        raise ValueError('no evaluated conditions to plot')
    out.mkdir(parents=True)
    names = {'bent_no_cable': 'Bent / no cable', 'bent_cable': 'Bent / cable',
             'mixed_cable': 'Mixed / cable'}
    colors = {'bent_no_cable': '#217F89', 'bent_cable': '#E58B2A', 'mixed_cable': '#426EB4'}
    counts = [25, 50, 100]
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.dpi': 120})

    def save(fig, name):
        fig.savefig(out / f'{name}.png', dpi=200, bbox_inches='tight')
        fig.savefig(out / f'{name}.pdf', bbox_inches='tight')
        plt.close(fig)

    # The table and plots use the same weights, policy, target identity and denominator.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    methods = ['A0', 'A1', 'A2', 'A4', 'B']
    for ax, (scene, title) in zip(axes, names.items()):
        x = np.arange(3)
        for j, method in enumerate(methods):
            values = []
            for n in counts:
                row = next((r for r in rows if (r['scene'], r['n'], r['method']) == (scene, n, method)), None)
                values.append(100 * row['correct'] / n if row else np.nan)
            ax.bar(x + (j - 2) * .15, values, width=.15, label=method)
        ax.set(title=title, xticks=x, xticklabels=counts, xlabel='Inspection targets', ylim=(0, 105))
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Correct target + state / all targets (%)')
    axes[-1].legend(ncol=5, loc='upper center', bbox_to_anchor=(.5, 1.22), fontsize=9)
    fig.suptitle('Fixed and mobile observation | one declared run per condition', y=1.12)
    fig.tight_layout()
    save(fig, 'fixed_mobile_comparison')

    mobile = [r for r in rows if r['method'] == 'B']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for scene, title in names.items():
        part = sorted((r for r in mobile if r['scene'] == scene), key=lambda r: r['n'])
        if not part:
            continue
        ns = [r['n'] for r in part]
        axes[0].plot(ns, [100 * r['captured'] / r['n'] for r in part], 'o-', color=colors[scene], label=title)
        axes[1].plot(ns, [r['wall_s'] / 60 if r.get('wall_s') is not None else np.nan for r in part],
                     'o-', color=colors[scene], label=title)
        for row in part:
            if row.get('return_home') is False and row.get('wall_s') is not None:
                axes[1].annotate('Return failed', (row['n'], row['wall_s'] / 60),
                                 xytext=(5, 8), textcoords='offset points', fontsize=8)
    axes[0].set(ylabel='Captured / all inspection targets (%)', ylim=(0, 105))
    axes[1].set(ylabel='Mission wall time (min)', ylim=(0, None))
    for ax in axes:
        ax.set(xlabel='Inspection targets', xticks=counts)
        ax.grid(alpha=.2)
    axes[1].legend(fontsize=9)
    fig.suptitle('Mobile B: image acquisition and execution time | single runs, no error bars')
    fig.tight_layout()
    save(fig, 'mobile_acquisition_time')

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(3)
    for scene, offset, color in [('bent_no_cable', -.18, colors['bent_no_cable']), ('bent_cable', .18, colors['bent_cable'])]:
        for i, n in enumerate(counts):
            row = next((r for r in mobile if (r['scene'], r['n']) == (scene, n)), None)
            if row is None or row.get('wall_s') is None:
                continue
            total = row['wall_s'] / 60
            target = row.get('target_timeout_wall_s', 0) / 60
            home = row.get('return_timeout_wall_s', 0) / 60
            other = total - target - home
            if other < -1e-6:
                raise ValueError('timeout duration exceeds mission time')
            px = x[i] + offset
            ax.bar(px, max(0, other), .32, color=color, label=names[scene] if i == 0 else None)
            if target:
                ax.bar(px, target, .32, bottom=other, color='#BE4545',
                       label='Target timeout attempts' if 'Target timeout attempts' not in ax.get_legend_handles_labels()[1] else None)
            if home:
                ax.bar(px, home, .32, bottom=other + target, color='#78529C',
                       label='Return timeout attempt' if 'Return timeout attempt' not in ax.get_legend_handles_labels()[1] else None)
            ax.annotate(f'{total:.1f}', (px, total), ha='center', va='bottom', fontsize=9)
    ax.set(xticks=x, xticklabels=counts, xlabel='Inspection targets', ylabel='Mission wall time (min)', ylim=(0, None))
    ax.set_title('Bent: time spent in failed navigation attempts')
    ax.grid(axis='y', alpha=.2)
    ax.legend(fontsize=8)
    fig.text(.5, -.03, 'Timeout attempt durations include motion, stalls and recovery; they are not pure waiting time.',
             ha='center', fontsize=9)
    fig.tight_layout()
    save(fig, 'bent_cable_time')

    total = report['mobile_totals']
    fig, ax = plt.subplots(figsize=(9, 3.8))
    labels = ['Correct target\n+ state', 'Hold', 'Wrong target /\nunmatched / state', 'Not captured']
    values = [total['correct'], total['hold'], sum(total[k] for k in ('wrong_target', 'unmatched_box', 'wrong_state')), total['not_captured']]
    ax.bar(labels, values, color=['#248F7D', '#A892C6', '#BE4545', '#A0A6AE'])
    for i, value in enumerate(values):
        ax.annotate(str(value), (i, value), ha='center', va='bottom')
    ax.set(ylabel='Inspection opportunities', title=f"Mobile RGB outcomes: {total['n']} target opportunities, {total['captured']} photos")
    ax.grid(axis='y', alpha=.2)
    fig.text(.5, -.02, 'Nested target subsets repeat physical fittings. Counts are opportunities, not unique objects.', ha='center', fontsize=9)
    fig.tight_layout()
    save(fig, 'rgb_outcomes')
    return sorted(p.name for p in out.iterdir())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps({'files': plot(args.results, args.out)}))


if __name__ == '__main__':
    main()
