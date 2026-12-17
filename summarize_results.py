#!/usr/bin/env python3
"""Print the useful MIA metrics and optionally the identified dataset IDs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


ID_FIELDS = {
    'correct': 'correctly_identified_ids',
    'members': 'recovered_member_ids',
    'non-members': 'correctly_rejected_non_member_ids',
    'false-positives': 'false_positive_ids',
    'missed-members': 'missed_member_ids',
}


AGGREGATE_METRICS = (
    'auc', 'tpr_at_fpr_0.001', 'tpr_at_fpr_0.01', 'tpr_at_fpr_0.1',
    'attack_accuracy', 'membership_advantage', 'model_accuracy', 'recovered_member_count',
    'model_train_accuracy', 'model_test_accuracy', 'accuracy_generalization_gap',
    'model_train_loss', 'model_test_loss', 'loss_generalization_gap',
    'attack_optimization_seconds', 'attack_evaluation_seconds',
    'target_model_queries_total', 'target_model_queries_calibration', 'target_model_queries_setup',
    'target_model_queries_curve',
    'target_model_queries_mean_per_audit_sample',
    'audit_samples_per_evaluation_second',
    'recovered_members_per_1000_target_queries',
)


def load_rows(path: Path) -> list[dict]:
    if path.is_dir():
        path = path / 'results.json'
    with path.open(encoding='utf-8') as handle:
        records = json.load(handle)
    return [{'__params__': record.get('params', {}), **record['metrics']} for record in records]


def load_recursive(path: Path) -> list[dict]:
    paths = [path] if path.is_file() else sorted(path.rglob('results.json'))
    if not paths:
        raise FileNotFoundError(f'No results.json files found below {path}')
    rows = []
    for result_path in paths:
        rows.extend(load_rows(result_path))
    return rows


def t_critical_95(degrees_of_freedom: int) -> float:
    # Two-sided Student-t 97.5th percentiles; normal approximation after 30 df.
    values = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306,
              2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120,
              2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064,
              2.060, 2.056, 2.052, 2.048, 2.045, 2.042)
    return values[degrees_of_freedom - 1] if degrees_of_freedom <= 30 else 1.96


def uncertainty(values: list[float], bounds: tuple[float | None, float | None] = (None, None)) -> dict:
    n = len(values)
    mean = statistics.fmean(values)
    if n < 2:
        return {'n': n, 'mean': mean, 'std': 0.0,
                'ci95_low': mean, 'ci95_high': mean}
    std = statistics.stdev(values)
    margin = t_critical_95(n - 1) * std / math.sqrt(n)
    low, high = mean - margin, mean + margin
    if bounds[0] is not None:
        low = max(bounds[0], low)
    if bounds[1] is not None:
        high = min(bounds[1], high)
    return {'n': n, 'mean': mean, 'std': std,
            'ci95_low': low, 'ci95_high': high}


# The fields that name a group of results, in the order of its label.
LABEL_FIELDS = (
    'dataset_name', 'attacker_mode', 'attack_version', 'attacker_model_name', 'defender_mode', 'defense_version',
    'defender_model_name', 'shared_code_version', 'synthetic_seed',
)


def label_of(group: dict) -> str:
    """Return a group's label, e.g. 'purchase: lira v1 (tabular_mlp) vs vanilla v1 (tabular_mlp), shared code v1,
    decision_rule=calibrated'."""
    label = (f"{group.get('dataset_name')}: {group.get('attacker_mode')} v{group.get('attack_version')} "
             f"({group.get('attacker_model_name')}) vs {group.get('defender_mode')} v{group.get('defense_version')} "
             f"({group.get('defender_model_name')}), shared code v{group.get('shared_code_version')}")
    if group.get('synthetic_seed') is not None:
        label += f", synthetic seed {group['synthetic_seed']}"
    params = {key: value for key, value in group.items() if key not in LABEL_FIELDS and key != 'comparison_key'}
    return label + ''.join(f', {key}={value}' for key, value in sorted(params.items()))


def flatten(settings: dict, prefix: str = '') -> dict:
    """Return nested settings as one dict by dotted path, e.g. {'defender.train.lr': 0.1}."""
    flat = {}
    for key, value in settings.items():
        path = f'{prefix}.{key}' if prefix else key
        if isinstance(value, dict) and value:
            flat.update(flatten(value, path))
        else:
            flat[path] = value
    return flat


def mark_differences(groups: list[dict]) -> None:
    """Give each group whose label another group shares the settings in which they differ, as 'differs_in'."""
    by_label = {}
    for group in groups:
        if group['settings'] is not None:
            by_label.setdefault(label_of(group['group']), []).append(group)
    for same in by_label.values():
        if len(same) < 2:
            continue
        flats = [flatten(group['settings']) for group in same]
        paths = sorted(set().union(*flats))
        differing = [path for path in paths
                     if len({json.dumps(flat.get(path, '(absent)'), sort_keys=True, default=str)
                             for flat in flats}) > 1]
        for group, flat in zip(same, flats):
            group['differs_in'] = {path: flat.get(path, '(absent)') for path in differing}


def older_group(row: dict) -> dict:
    """Return the settings that grouped a result before results recorded their comparison settings."""
    identity_fields = (
        'attacker_mode', 'defender_mode', 'defender_model_name', 'dataset_name',
        'defender_split', 'attacker_split', 'audit_in_percentage',
        'configured_audit_samples', 'configured_shadow_datasets', 'configured_calibration_samples', 'calibration_fpr',
    )
    params = {field: row.get(field) for field in identity_fields if row.get(field) is not None}
    for field in ('attacker_configuration', 'defense_configuration',
                  'defender_training_configuration', 'attacker_training_configuration'):
        if row.get(field) is not None:
            params[field] = row[field]
    params.update(row.get('__params__', {}))
    return params


def aggregate_rows(rows: list[dict]) -> list[dict]:
    """Group the results that differ only in their seed, and give each group's metrics with their uncertainty.

    A result groups by its comparison key and its decision rule. A result of an older run, without a comparison key,
    groups by the settings it recorded, as before.
    """
    groups = {}
    for row in rows:
        if row.get('comparison_key') is not None:
            group = {field: row[field] for field in LABEL_FIELDS if row.get(field) is not None}
            group.update(row.get('__params__', {}))
            group['comparison_key'] = row['comparison_key']
            settings = row.get('comparison_settings')
        else:
            group, settings = older_group(row), None
        key = json.dumps([settings is None, group], sort_keys=True, default=str)
        groups.setdefault(key, {'group': group, 'settings': settings, 'rows': []})['rows'].append(row)
    grouped_list = [groups[key] for key in sorted(groups)]
    mark_differences(grouped_list)

    aggregated = []
    for grouped in grouped_list:
        group = grouped['rows']
        output = {'group': grouped['group'], 'num_runs': len(group),
                  'seeds': sorted({row.get('seed') for row in group if row.get('seed') is not None}),
                  'metrics': {}}
        if 'differs_in' in grouped:
            output['differs_in'] = grouped['differs_in']
        if grouped['settings'] is not None:
            output['settings'] = grouped['settings']
        for metric in AGGREGATE_METRICS:
            values = [float(row[metric]) for row in group
                      if row.get(metric) is not None and isinstance(row.get(metric), (int, float))]
            if values:
                bounded_ratios = {'auc', 'tpr_at_fpr_0.001', 'tpr_at_fpr_0.01',
                                  'tpr_at_fpr_0.1', 'attack_accuracy', 'membership_advantage', 'model_accuracy',
                                  'model_train_accuracy', 'model_test_accuracy'}
                if metric in bounded_ratios:
                    bounds = (0.0, 1.0)
                elif metric in {'accuracy_generalization_gap', 'loss_generalization_gap'}:
                    bounds = (None, None)
                else:
                    bounds = (0.0, None)
                output['metrics'][metric] = uncertainty(values, bounds=bounds)
        aggregated.append(output)
    return aggregated


def group_heading(row: dict) -> list[str]:
    """Return the lines that name an aggregated group: its label, runs and seeds, then the settings in which it
    differs from groups of the same label."""
    name = label_of(row['group']) if 'settings' in row else row['group']
    lines = [f"{name} ({row['num_runs']} runs; seeds={row['seeds']})"]
    if 'differs_in' in row:
        lines.append('  differs in: ' + '; '.join(f'{path}={value}' for path, value in row['differs_in'].items()))
    return lines


def save_aggregates(rows: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'aggregate_summary.json').open('w', encoding='utf-8') as handle:
        json.dump(rows, handle, indent=2)
    flat_rows = []
    for row in rows:
        flat = {**row['group'], 'num_runs': row['num_runs'],
                'seeds': ','.join(str(seed) for seed in row['seeds'])}
        if 'differs_in' in row:
            flat['differs_in'] = '; '.join(f'{path}={value}' for path, value in row['differs_in'].items())
        for metric, stats in row['metrics'].items():
            for statistic, result in stats.items():
                flat[f'{metric}_{statistic}'] = result
        flat_rows.append(flat)
    columns = sorted({key for row in flat_rows for key in row})
    with (output_dir / 'aggregate_summary.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(flat_rows)


def value(row: dict, name: str) -> str:
    item = row.get(name)
    if isinstance(item, float):
        return f'{item:.4f}'
    return '-' if item is None else str(item)


def ranged(row: dict, name: str) -> str:
    """Return a metric with its 90% range when the result records one, e.g. "0.8260 (90%: 0.8011-0.8502)"."""
    low, high = row.get(f'{name}_low'), row.get(f'{name}_high')
    if low is None or high is None:
        return value(row, name)
    return f'{value(row, name)} (90%: {low:.4f}-{high:.4f})'


def tpr_text(row: dict, level: str) -> str:
    """Return the TPR at a false-positive rate with its range; "unreachable" when the attack's lowest false-positive
    rate is above it, with the TPR at that rate; "rough" when the rate allows too few false positives among the
    non-members."""
    name = f'tpr_at_fpr_{level}'
    if row.get(name) is None and row.get('lowest_fpr') is not None:
        return (f"unreachable (lowest FPR {row['lowest_fpr']:.4f}, TPR there "
                f"{value(row, 'tpr_at_lowest_fpr')})")
    return ranged(row, name) + (', rough' if row.get(f'{name}_reliable') is False else '')


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Summarize a mia_bench results.json file or its containing directory.')
    parser.add_argument('path', type=Path)
    parser.add_argument('--ids', choices=ID_FIELDS, help='Also print one category of dataset IDs.')
    parser.add_argument('--aggregate', action='store_true',
                        help='Recursively aggregate repeated seeds/models with 95% confidence intervals.')
    parser.add_argument('--output-dir', type=Path,
                        help='Directory for aggregate_summary.json/csv (defaults to PATH).')
    args = parser.parse_args()

    if args.aggregate:
        rows = aggregate_rows(load_recursive(args.path))
        output_dir = args.output_dir or (args.path if args.path.is_dir() else args.path.parent)
        save_aggregates(rows, output_dir)
        older = sum(row['num_runs'] for row in rows if 'settings' not in row)
        if older:
            print(f'{older} results come from runs that did not record their comparison settings: they are grouped '
                  f'by the settings they recorded, as before.')
        for row in rows:
            for line in group_heading(row):
                print(line)
            for metric, stats in row['metrics'].items():
                print(f"  {metric}: {stats['mean']:.4f} ± {stats['std']:.4f} "
                      f"(95% CI {stats['ci95_low']:.4f}–{stats['ci95_high']:.4f})")
        print(f'Aggregate files written to {output_dir}')
        return

    rows = load_rows(args.path)
    columns = ('auc', 'model_accuracy', 'attack_accuracy', 'balanced_accuracy',
               'precision', 'recall', 'f1', 'tpr_at_fpr_0.01',
               'true_positives', 'true_negatives', 'false_positives', 'false_negatives')
    for index, row in enumerate(rows, 1):
        params = row.get('__params__', {})
        print(f'Result {index}' + (f' ({params})' if params else ''))
        print(f"  AUC: {ranged(row, 'auc')} | model accuracy: {value(row, 'model_accuracy')} | "
              f"attack accuracy: {value(row, 'attack_accuracy')}")
        print(f"  TPR@0.1%FPR: {tpr_text(row, '0.001')} | TPR@1%FPR: {tpr_text(row, '0.01')}")
        print(f"  balanced accuracy: {value(row, 'balanced_accuracy')} | "
              f"precision/recall/F1: {value(row, 'precision')}/{value(row, 'recall')}/{value(row, 'f1')}")
        print(f"  TP/TN/FP/FN: {value(row, 'true_positives')}/{value(row, 'true_negatives')}/"
              f"{value(row, 'false_positives')}/{value(row, 'false_negatives')}")
        print(f"  train/test accuracy: {value(row, 'model_train_accuracy')}/"
              f"{value(row, 'model_test_accuracy')} | generalization gap: "
              f"{value(row, 'accuracy_generalization_gap')}")
        print(f"  attack optimize/evaluate seconds: {value(row, 'attack_optimization_seconds')}/"
              f"{value(row, 'attack_evaluation_seconds')} | target queries: "
              f"{value(row, 'target_model_queries_total')} (setup: {value(row, 'target_model_queries_setup')})")
        if args.ids:
            field = ID_FIELDS[args.ids]
            print(f'  {field}: {row.get(field, [])}')


if __name__ == '__main__':
    main()
