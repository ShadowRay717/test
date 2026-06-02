# coding: utf-8
r"""
Parse training log file and plot per-epoch training curves.
Usage:
    python plot_training.py                           # auto-select latest log
    python plot_training.py log/xxx.log               # specify log file
    python plot_training.py -m recall@20 ndcg@20      # custom metrics
    python plot_training.py --compare                 # all runs comparison
    python plot_training.py -r 3                      # specific run only
If no metric specified, defaults to: recall@10 recall@20 ndcg@10 ndcg@20
"""

import os
import re
import sys
import argparse
import matplotlib.pyplot as plt

DEFAULT_METRICS = ['recall@10', 'recall@20', 'ndcg@10', 'ndcg@20']
COLORS = plt.cm.tab10.colors


def parse_log(log_path):
    with open(log_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    runs = []
    current_run = None
    current_train_loss = {}
    current_valid = {}
    current_test = {}
    current_epoch = 0

    train_pat = re.compile(r'epoch (\d+) training .* train loss: ([\d.]+)')
    valid_score_pat = re.compile(r'epoch (\d+) evaluating .* valid_score: ([\d.]+)')
    run_start_pat = re.compile(r'=========(\d+)/(\d+): Parameters:')

    for idx, line in enumerate(lines):
        run_match = run_start_pat.search(line)
        if run_match:
            if current_run is not None:
                current_run['train_loss'] = current_train_loss
                current_run['valid_metrics'] = current_valid
                current_run['test_metrics'] = current_test
                runs.append(current_run)
            current_run = {
                'idx': int(run_match.group(1)),
                'total': int(run_match.group(2)),
                'line': line.strip(),
            }
            current_train_loss = {}
            current_valid = {}
            current_test = {}
            continue

        train_match = train_pat.search(line)
        if train_match:
            epoch = int(train_match.group(1))
            loss = float(train_match.group(2))
            current_train_loss[epoch] = loss
            continue

        valid_score_match = valid_score_pat.search(line)
        if valid_score_match:
            epoch = int(valid_score_match.group(1))
            current_epoch = epoch
            continue

        if 'valid result:' in line and 'best valid result:' not in line:
            if idx + 1 < len(lines):
                metric_line = lines[idx + 1].strip()
                metrics = _parse_metric_line(metric_line)
                if metrics:
                    current_valid[current_epoch] = metrics
            continue

        if 'test result:' in line:
            if idx + 1 < len(lines):
                metric_line = lines[idx + 1].strip()
                metrics = _parse_metric_line(metric_line)
                if metrics:
                    current_test[current_epoch] = metrics
            continue

    if current_run is not None:
        current_run['train_loss'] = current_train_loss
        current_run['valid_metrics'] = current_valid
        current_run['test_metrics'] = current_test
        runs.append(current_run)

    return runs


def _parse_metric_line(line):
    metrics = {}
    for match in re.finditer(r'([a-zA-Z]+)@(\d+): ([\d.]+)', line):
        name = match.group(1).lower()
        k = int(match.group(2))
        value = float(match.group(3))
        key = f'{name}@{k}'
        metrics[key] = value
    return metrics if metrics else None


def plot_run_loss(run, output_dir):
    run_label = f"run_{run['idx']}"
    epochs = sorted(run['train_loss'].keys())
    losses = [run['train_loss'][e] for e in epochs]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, losses, 'b-', linewidth=1.5, label='Training Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(f'{run_label}: Training Loss')
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.suptitle(f"SMORE - {run['line'][:80]}", fontsize=9)
    plt.tight_layout()

    path = os.path.join(output_dir, f'run_{run["idx"]}_loss.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {path}')


def plot_run_metric(run, output_dir, metric):
    run_label = f"run_{run['idx']}"

    epochs_valid = sorted(run['valid_metrics'].keys())
    epochs_test = sorted(run['test_metrics'].keys())

    valid_x = [e for e in epochs_valid if metric in run['valid_metrics'][e]]
    valid_y = [run['valid_metrics'][e][metric] for e in valid_x]
    test_x = [e for e in epochs_test if metric in run['test_metrics'][e]]
    test_y = [run['test_metrics'][e][metric] for e in test_x]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(valid_x, valid_y, 'g-', linewidth=1.5, marker='.', markersize=2, label=f'Valid {metric}')
    ax.plot(test_x, test_y, 'r-', linewidth=1.5, marker='.', markersize=2, label=f'Test {metric}')
    ax.set_xlabel('Epoch')
    ax.set_ylabel(metric)
    ax.set_title(f'{run_label}: {metric}')
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.suptitle(f"SMORE - {run['line'][:80]}", fontsize=9)
    plt.tight_layout()

    metric_name = metric.replace('@', '_at_')
    path = os.path.join(output_dir, f'run_{run["idx"]}_{metric_name}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {path}')


def plot_run_all(run, output_dir, metrics):
    os.makedirs(output_dir, exist_ok=True)
    plot_run_loss(run, output_dir)
    for metric in metrics:
        plot_run_metric(run, output_dir, metric)


def plot_comparison_loss(runs, output_dir):
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, run in enumerate(runs):
        c = COLORS[i % len(COLORS)]
        epochs = sorted(run['train_loss'].keys())
        losses = [run['train_loss'][e] for e in epochs]
        ax.plot(epochs, losses, color=c, linewidth=1, alpha=0.7, label=f"Run {run['idx']}")
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Training Loss')
    ax.set_title('Training Loss Comparison')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=3)

    plt.tight_layout()
    path = os.path.join(output_dir, 'comparison_loss.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {path}')


def plot_comparison_metric(runs, output_dir, metric):
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, run in enumerate(runs):
        c = COLORS[i % len(COLORS)]
        epochs_v = sorted(run['valid_metrics'].keys())
        scores = [run['valid_metrics'][e][metric] for e in epochs_v if metric in run['valid_metrics'][e]]
        epochs_vc = [e for e in epochs_v if metric in run['valid_metrics'][e]]
        ax.plot(epochs_vc, scores, color=c, linewidth=1, alpha=0.7, label=f"Run {run['idx']}")
    ax.set_xlabel('Epoch')
    ax.set_ylabel(f'Valid {metric}')
    ax.set_title(f'Valid {metric} Comparison')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=3)

    plt.tight_layout()
    metric_name = metric.replace('@', '_at_')
    path = os.path.join(output_dir, f'comparison_{metric_name}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {path}')


def plot_comparison_all(runs, output_dir, metrics):
    os.makedirs(output_dir, exist_ok=True)
    plot_comparison_loss(runs, output_dir)
    for metric in metrics:
        plot_comparison_metric(runs, output_dir, metric)


def main():
    parser = argparse.ArgumentParser(description='Plot training curves from SMORE log files.')
    parser.add_argument('log_file', nargs='?', default=None,
                        help='Path to the training log file. Auto-selects latest if omitted.')
    parser.add_argument('--metric', '-m', type=str, nargs='+', default=DEFAULT_METRICS,
                        help='Metrics to plot (e.g. recall@10 ndcg@20). Default: recall@10 recall@20 ndcg@10 ndcg@20')
    parser.add_argument('--output', '-o', type=str, default='plots',
                        help='Output directory for figures. Default: src/plots/')
    parser.add_argument('--run', '-r', type=int, default=None,
                        help='Plot a specific run index (1-based). If not set, plot the last run only.')
    parser.add_argument('--compare', action='store_true',
                        help='Plot comparison of all runs in one figure.')
    args = parser.parse_args()

    if args.log_file:
        log_path = args.log_file
        if not os.path.isabs(log_path):
            log_path = os.path.abspath(log_path)
    else:
        log_dir = os.path.join(os.path.dirname(__file__), 'log')
        if not os.path.exists(log_dir):
            print(f'No log directory found: {log_dir}')
            sys.exit(1)
        log_files = [f for f in os.listdir(log_dir) if f.endswith('.log')]
        if not log_files:
            print('No log files found.')
            sys.exit(1)
        log_files.sort(key=lambda f: os.path.getmtime(os.path.join(log_dir, f)), reverse=True)
        log_path = os.path.join(log_dir, log_files[0])
        print(f'Auto-selected log: {log_files[0]}')

    metrics = [m.lower() for m in args.metric]

    print(f'Parsing: {log_path}')
    runs = parse_log(log_path)
    print(f'Found {len(runs)} hyper-parameter combination(s).')

    for run in runs:
        n_epochs = len(run['train_loss'])
        n_eval = len(run['valid_metrics'])
        print(f"  Run {run['idx']}: {n_epochs} training epochs, {n_eval} eval steps")

    output_dir = os.path.join(os.path.dirname(__file__), args.output)

    if args.compare and len(runs) > 1:
        plot_comparison_all(runs, output_dir, metrics)
    elif args.run is not None:
        for run in runs:
            if run['idx'] == args.run:
                plot_run_all(run, output_dir, metrics)
                break
        else:
            print(f'Run {args.run} not found.')
    else:
        last_run = runs[-1]
        plot_run_all(last_run, output_dir, metrics)


if __name__ == '__main__':
    main()
