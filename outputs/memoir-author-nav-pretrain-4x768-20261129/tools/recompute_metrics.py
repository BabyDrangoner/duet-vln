#!/usr/bin/env python3
"""Independently verify saved Memoir IR2R predictions on CPU, without inference.

Reads submit_<split>.json and <split>.json (author metrics), original annotations,
official tours, and connectivity graphs. Writes only the explicitly named report.
The audit checks episode metrics, official tour membership and all three tour
metrics using independent graph-distance and constrained-DTW implementations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, default=Path(__file__).resolve().parents[1] / 'model' / 'composition.json')
    parser.add_argument('--checkpoint', type=Path, default=Path(__file__).resolve().parents[1] / 'checkpoint.json')
    parser.add_argument('--predictions-dir', type=Path,
                        help='Directory containing author submit_<split>.json and <split>.json')
    parser.add_argument('--datasets', type=Path, help='Directory containing R2R/')
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--report', type=Path, required=True, help='New JSON report path; must not exist')
    parser.add_argument('--atol', type=float, default=1e-8,
                        help='Absolute metric tolerance; default 1e-8, without relative tolerance')
    return parser.parse_args()


def graph_distances(path, nx):
    """Replicate author graph edge construction, independently of its modules."""
    rows = read_json(path)
    graph = nx.Graph()
    for index, row in enumerate(rows):
        if not row['included']:
            continue
        require(len(row['unobstructed']) == len(rows), f'Invalid graph adjacency: {path}')
        for other_index, connected in enumerate(row['unobstructed']):
            other = rows[other_index]
            if connected and other['included']:
                require(other['unobstructed'][index], f'Graph is not undirected: {path}')
                distance = ((row['pose'][3] - other['pose'][3]) ** 2 +
                            (row['pose'][7] - other['pose'][7]) ** 2 +
                            (row['pose'][11] - other['pose'][11]) ** 2) ** 0.5
                require(math.isfinite(distance), f'Nonfinite graph edge: {path}')
                graph.add_edge(row['image_id'], other['image_id'], weight=distance)
    return dict(nx.all_pairs_dijkstra_path_length(graph, weight='weight'))


def episode_metrics(prediction, reference, distances, np):
    """Use reported/finalized navigation path, never a teacher/oracle substitute."""
    segments = prediction['trajectory']
    require(isinstance(segments, list) and segments and
            all(isinstance(segment, list) and segment and
                all(isinstance(node, str) for node in segment) for segment in segments),
            'Author trajectory must be a nonempty list of nonempty viewpoint-ID segments')
    path = sum(segments, [])
    require(reference and path[0] == reference[0], 'Predicted path does not start at reference start')
    error = distances[path[-1]][reference[-1]]
    trajectory_length = np.sum([distances[a][b] for a, b in zip(path[:-1], path[1:])])
    reference_length = np.sum([distances[a][b] for a, b in zip(reference[:-1], reference[1:])])
    success = float(error < 3.0)
    spl = success * reference_length / max(trajectory_length, reference_length, 0.01)

    # Same recurrence/order/float64 costs as author cal_dtw, with two rows only.
    previous = np.full(len(reference) + 1, np.inf, dtype=np.float64)
    previous[0] = 0.0
    for node in path:
        current = np.full(len(reference) + 1, np.inf, dtype=np.float64)
        for index, reference_node in enumerate(reference, start=1):
            current[index] = distances[node][reference_node] + min(
                previous[index], current[index - 1], previous[index - 1])
        previous = current
    ndtw = np.exp(-previous[-1] / (3.0 * len(reference)))
    result = {'sr': success, 'spl': spl,
              'nav_error': error, 'lengths': trajectory_length,
              'nDTW': ndtw, 'SDTW': success * ndtw,
              'action_steps': len(segments) - 1, 'steps': len(path) - 1}
    require(all(math.isfinite(value) for value in result.values()), 'Nonfinite episode metric')
    return result


def tour_ndtw(predicted_episodes, reference_episodes, distances):
    """Reproduce the author's symmetric1 DTW with pinned columns at episode boundaries."""
    path, reference = [], []
    forced_rows = {}
    for index, (episode, target) in enumerate(zip(predicted_episodes, reference_episodes)):
        require(episode and target, 'An official tour contains an empty episode path')
        if index:
            forced_rows[len(reference) - 1] = len(path) - 1
            forced_rows[len(reference)] = len(path)
        path.extend(episode)
        reference.extend(target)

    previous = [math.inf] * (len(reference) + 1)
    previous[0] = 0.0
    for i, node in enumerate(path):
        current = [math.inf] * (len(reference) + 1)
        costs = distances[node]
        for j, goal in enumerate(reference):
            if j not in forced_rows or i == forced_rows[j]:
                current[j + 1] = costs[goal] + min(previous[j + 1], current[j], previous[j])
        previous = current
    require(math.isfinite(previous[-1]), 'Constrained tour DTW has no finite alignment')
    return math.exp(-previous[-1] / (3 * len(reference)))


def tour_metrics(tours, predictions, references, scores, cache):
    count = len(predictions)
    aggregate = {'t-sr': 0.0, 't-spl': 0.0, 't-nDTW': 0.0}
    for scan, scan_tours in tours.items():
        distances = cache[scan]
        for tour in scan_tours:
            weighted_sr = weighted_spl = total_weight = 0.0
            predicted_episodes, reference_episodes = [], []
            for instr_id in tour:
                pred = predictions[instr_id]
                target = references[instr_id]['path']
                row = scores[instr_id]
                # Author weights use shortest start-to-goal distance at reset.
                goal_distance = distances[target[0]][target[-1]]
                require(goal_distance > 0 and math.isclose(goal_distance, pred['gt_length'], abs_tol=1e-8),
                        f'Incorrect recorded start-to-goal distance: {instr_id}')
                weight = max(goal_distance, row['lengths']) / goal_distance
                weighted_sr += weight * row['sr']
                weighted_spl += weight * row['spl']
                total_weight += weight
                # Table II tour nDTW uses the first viewpoint in each action
                # segment. Episode-level nDTW uses every node in each segment.
                predicted_episodes.append([segment[0] for segment in pred['trajectory']])
                reference_episodes.append(target)
            share = len(tour) / count
            aggregate['t-sr'] += share * weighted_sr / total_weight
            aggregate['t-spl'] += share * weighted_spl / total_weight
            aggregate['t-nDTW'] += share * tour_ndtw(predicted_episodes, reference_episodes, distances)
    return {key: float(100.0 * value) for key, value in aggregate.items()}


def check_split(split, predictions_dir, datasets, protocol, nx, np, cache, hashed_assets, atol):
    prediction_path = predictions_dir / f'submit_{split}.json'
    saved_metrics_path = predictions_dir / f'{split}.json'
    annotation_path = datasets / 'R2R' / 'annotations' / f'R2R_{split}_enc.json'
    tours_path = datasets / 'R2R' / 'tours_iVLN.json'

    def verify_asset(path):
        relative = str(path.relative_to(datasets))
        actual = sha(path)
        require(relative in protocol['assets'], f'Asset not bound by protocol: {relative}')
        require(actual == protocol['assets'][relative], f'Asset SHA256 mismatch: {relative}')
        hashed_assets[relative] = actual

    verify_asset(annotation_path)
    verify_asset(tours_path)
    annotations = read_json(annotation_path)
    tours = read_json(tours_path)[split]
    references = {}
    for item in annotations:
        for index, _instruction in enumerate(item['instructions']):
            instr_id = f"{item['path_id']}_{index}"
            require(instr_id not in references, f'Duplicate annotation ID: {instr_id}')
            references[instr_id] = {'scan': item['scan'], 'path': item['path']}
    tour_ids, tour_count = [], 0
    for scan, scan_tours in tours.items():
        for tour in scan_tours:
            tour_count += 1
            for instr_id in tour:
                require(instr_id in references and references[instr_id]['scan'] == scan,
                        f'Official tour ID missing or wrong scene: {instr_id}')
                require(len(references[instr_id]['path']) > 1,
                        f'Official tour has path excluded by author gt_trajs: {instr_id}')
                tour_ids.append(instr_id)
    expected = protocol['coverage'][split]
    wanted_ids = set(tour_ids)
    require(len(tour_ids) == len(wanted_ids) == expected['episodes'], f'{split}: tour episode count mismatch')
    require(tour_count == expected['tours'] and len(tours) == expected['scenes'],
            f'{split}: tour/scene count mismatch')
    require(len(references) == expected['annotations'], f'{split}: annotation count mismatch')
    excluded = sorted(set(references) - wanted_ids)
    require(excluded == expected['excluded_annotation_ids'], f'{split}: excluded annotation IDs differ')
    predictions = read_json(prediction_path)
    require(isinstance(predictions, list), f'{split}: saved predictions must be a list')
    observed_ids = [prediction['instr_id'] for prediction in predictions]
    require(len(observed_ids) == len(set(observed_ids)) == len(wanted_ids),
            f'{split}: duplicate/missing predicted IDs')
    require(set(observed_ids) == wanted_ids,
            f'{split}: prediction ID coverage differs from official tours')

    rows = []
    for prediction in predictions:
        reference = references[prediction['instr_id']]
        scan = reference['scan']
        require(prediction['scan'] == scan, f"Wrong prediction scan: {prediction['instr_id']}")
        # Saved gt_path is corroboration only: metric reference always comes from annotations.
        require(prediction.get('gt_path') == reference['path'],
                f"Saved reference differs from original annotations: {prediction['instr_id']}")
        if scan not in cache:
            graph_path = datasets / 'R2R' / 'connectivity' / f'{scan}_connectivity.json'
            verify_asset(graph_path)
            cache[scan] = graph_distances(graph_path, nx)
        rows.append(episode_metrics(prediction, reference['path'], cache[scan], np))

    # Author averages fractions before scaling by 100. Retain that operation
    # ordering rather than averaging already-scaled episode percentages.
    percent_metrics = {'sr', 'spl', 'nDTW', 'SDTW'}
    metrics = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        metrics[key] = float(np.mean(values) * (100 if key in percent_metrics else 1))
    metrics.update(tour_metrics(tours, dict(zip(observed_ids, predictions)), references,
                                dict(zip(observed_ids, rows)), cache))
    require(set(protocol['metrics']) <= metrics.keys(), f'{split}: protocol metric missing from CPU audit')
    saved = read_json(saved_metrics_path)['metrics']
    comparisons = {}
    for key, value in metrics.items():
        require(key in saved and isinstance(saved[key], (int, float)) and math.isfinite(saved[key]),
                f'{split}: missing/nonfinite saved metric {key}')
        absolute_error = abs(value - saved[key])
        comparisons[key] = {'recomputed': value, 'saved': saved[key],
                            'absolute_error': absolute_error, 'passes': absolute_error <= atol}
    return {'passes': all(row['passes'] for row in comparisons.values()),
            'coverage': {'predictions': len(predictions), 'unique_ids': len(wanted_ids),
                         'tours': tour_count, 'scenes': len(tours),
                         'annotations': len(references), 'excluded_annotation_ids': excluded},
            'metrics': metrics, 'comparisons': comparisons,
            'inputs': {'predictions_path': str(prediction_path), 'predictions_sha256': sha(prediction_path),
                       'saved_metrics_path': str(saved_metrics_path),
                       'saved_metrics_sha256': sha(saved_metrics_path)}}


def main():
    cli = options()
    require(math.isfinite(cli.atol) and cli.atol >= 0, 'atol must be finite and nonnegative')
    root = cli.root.resolve()
    predictions_dir = (cli.predictions_dir or root / 'results-seed0' / 'preds').resolve()
    datasets = (cli.datasets or root / 'assets' / 'datasets').resolve()
    protocol_path = (cli.protocol or root / 'method.json').resolve()
    report_path = cli.report.resolve()
    require(not report_path.exists(), 'Report already exists; choose a new report path')
    require(report_path not in [protocol_path, Path(__file__).resolve()] and
            not report_path.is_relative_to(datasets) and
            not report_path.is_relative_to(predictions_dir),
            'Report must be separate from input assets, source and original prediction directory')
    report = {'schema': 'memoir-ir2r-independent-metric-audit-v1', 'status': 'running',
              'started_unix_time': time.time(), 'atol': cli.atol, 'rtol': 0.0,
              'runner_sha256': sha(__file__), 'protocol_path': str(protocol_path),
              'protocol_sha256': sha(protocol_path),
              'definitions': {'sr': '100 * mean(distance(predicted_final, reference_goal) < 3.0)',
                  'spl': '100 * mean(success * reference_path_length / max(predicted_path_length, reference_path_length, 0.01))',
                  'nav_error': 'mean(graph distance from predicted final node to reference final node)',
                  'lengths': 'mean(sum of graph distances across consecutive flattened reported trajectory nodes)',
                  'nDTW': '100 * mean(exp(-DTW(reported_path, reference_path) / (3 * len(reference_path))))',
                  't-nDTW': 'tour-length weighted mean of normalized symmetric1 DTW with episode boundaries pinned and segment heads as the predicted tour path',
                  't-sr, t-spl': 'tour-length weighted means; within a tour episode weights are max(predicted length, start-to-goal distance) / start-to-goal distance'},
              'scope': 'CPU analysis of saved reported/finalized navigation trajectories; no inference or simulator',
              'not_checked': ['retrieval-quality metrics', 'CLS', 'oracle metrics'],
              'assets': {}, 'splits': {}}
    exit_code = 1
    try:
        import networkx as nx
        import numpy as np
        report['runtime'] = {'python': sys.version, 'networkx': nx.__version__, 'numpy': np.__version__}
        protocol = read_json(protocol_path)
        receipt = read_json(cli.receipt)
        checkpoint = read_json(cli.checkpoint)
        require(checkpoint['world_pretrain_step'] == 5000 and checkpoint['world_posttrain_updates'] == 0 and sha(cli.receipt) == checkpoint['identity_file_sha256'],
                'Inference export receipt mismatch')
        proof = read_json(predictions_dir.parent / 'provenance.json')
        registration = read_json(cli.registration)
        require(proof['status'] == 'complete' and proof['protocol_sha256'] == report['protocol_sha256'] and
                proof['weights_sha256'] == checkpoint['model_sha256'] and
                proof['checkpoint_id'] == checkpoint['checkpoint_id'] and
                registration['event'] == 'registered' and registration['access_id'] == proof['access_id'] and
                registration['request']['code_sha256'] == proof['runner_sha256'] and
                registration['request']['config_sha256'] == proof['protocol_sha256'] and
                registration['request']['checkpoint_sha256'] == proof['weights_sha256'],
                'Predictions lack matching completed inference and registered experiment identity')
        require(proof['look_ahead_steps'] == protocol['required_args']['look_ahead_steps'] and proof['look_ahead_steps'] == 5 and proof['world_posttrain_updates'] == 0, 'Horizon identity mismatch')
        report.update(access_id=proof['access_id'], checkpoint_id=proof['checkpoint_id'], look_ahead_steps=proof['look_ahead_steps'])
        cache = {}
        for split in ('val_seen', 'val_unseen'):
            report['splits'][split] = check_split(split, predictions_dir, datasets, protocol,
                                                  nx, np, cache, report['assets'], cli.atol)
            require(all(check['saved'] == proof['metrics'][split][name]
                        for name, check in report['splits'][split]['comparisons'].items()),
                    f'{split}: saved metrics disagree with completed inference provenance')
            print(json.dumps({'split': split, **report['splits'][split]['comparisons']}, sort_keys=True), flush=True)
        report['passes'] = all(value['passes'] for value in report['splits'].values())
        report['status'] = 'passed' if report['passes'] else 'metric_mismatch'
        exit_code = 0 if report['passes'] else 1
    except Exception as error:
        report.update(status='failed', passes=False,
                      error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
    finally:
        report['elapsed_seconds'] = time.time() - report['started_unix_time']
        report_path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation prevents accidental overwrite of any existing artifact.
        with report_path.open('x') as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write('\n')
    print(f"Metric audit {report['status']}: {report_path}", flush=True)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
