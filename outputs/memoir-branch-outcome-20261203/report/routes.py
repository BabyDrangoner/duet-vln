"""Verify training trajectories, including graph edges, official lengths and tour origin."""
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import networkx as nx

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1]
DATA = RUNS / 'memoir-colab-20261119/assets/datasets/R2R'
SPLIT = RUNS / 'memoir-colab-20261119/Memoir/configs/drama-split.json'
SPLIT_SHA = '56933bcaa45d6340338f9c205dda9205269d993638f80c4a249056e7a6f1db71'
ANNOT_SHA = '7745f32c24e40b75107c11593ec768eb2b26a5ab784675346abef3c9edf46d5c'
TOUR_SHA = '0ef3b8582e4389a800a4eabc37b81cc15486f86bccd748d168e0270015a49125'


def require(condition, text):
    if not condition:
        raise ValueError(text)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Routes:
    def __init__(self):
        annot = DATA / 'annotations/R2R_train_enc.json'
        tours = DATA / 'tours_iVLN.json'
        require((sha(SPLIT), sha(annot), sha(tours)) == (SPLIT_SHA, ANNOT_SHA, TOUR_SHA), 'Training assets changed')
        self.scenes = {s: set(read(SPLIT)[s]) for s in ('train_fit', 'train_dev')}
        require(not self.scenes['train_fit'] & self.scenes['train_dev'], 'Training scene leakage')
        self.labels = {f"{row['path_id']}_{j}": (row['scan'], row['path'])
                       for row in read(annot) for j in range(len(row['instructions']))}
        self.tours = {}
        for scan, scene_tours in read(tours)['train'].items():
            for tour_index, members in enumerate(scene_tours):
                for ordinal, instr_id in enumerate(members):
                    require(instr_id not in self.tours and self.labels[instr_id][0] == scan, 'Wrong tour data')
                    self.tours[instr_id] = (scan, tour_index, ordinal, len(members))
        self.asset_hashes = {}

    @lru_cache(maxsize=None)
    def graph(self, scan):
        file = DATA / 'connectivity' / f'{scan}_connectivity.json'
        mirror = RUNS / 'mattersim-research/connectivity' / file.name
        self.asset_hashes[scan] = sha(file)
        require(sha(mirror) == self.asset_hashes[scan], f'Training graph copy differs for {scan}')
        rows = read(file)
        graph = nx.Graph()
        for i, row in enumerate(rows):
            if not row['included']:
                continue
            for j in range(i):
                other = rows[j]
                if other['included'] and row['unobstructed'][j]:
                    require(other['unobstructed'][i], 'Asymmetric connectivity')
                    meters = math.sqrt(sum((row['pose'][axis] - other['pose'][axis]) ** 2 for axis in (3, 7, 11)))
                    require(meters > 0, 'Invalid physical edge length')
                    graph.add_edge(row['image_id'], other['image_id'], weight=meters)
        return graph

    @lru_cache(maxsize=None)
    def distances(self, scan, destination):
        return nx.single_source_dijkstra_path_length(self.graph(scan), destination, weight='weight')

    def score(self, instr_id, trajectory, raw):
        scan, reference = self.labels[instr_id]
        path = [v for segment in trajectory for v in segment]
        require(all(trajectory) and path and path[0] == reference[0], f'{instr_id}: wrong start')
        graph = self.graph(scan)
        for a, b in zip(path, path[1:]):
            require(a == b or graph.has_edge(a, b), f'{instr_id}: uncharged multi-hop movement {a} {b}')
        def length(nodes):
            return math.fsum(self.distances(scan, b)[a] for a, b in zip(nodes, nodes[1:]))
        meters = length(path)
        goal = self.distances(scan, reference[-1])
        error = goal[path[-1]]
        success = int(error < 3.0)
        gt_length = length(reference)
        scores = dict(success=success, spl=success * gt_length / max(gt_length, meters, 0.01),
                      trajectory_lengths=meters, nav_error=error, oracle_error=min(goal[v] for v in path))
        scores['oracle_success'] = int(scores['oracle_error'] < 3.0)
        require('success' in raw and 'spl' in raw, 'Episode outcomes missing')
        for k in scores.keys() & raw.keys():
            require(math.isclose(scores[k], raw[k], abs_tol=1e-6, rel_tol=0), f'{instr_id}: {k} mismatch')
        return scores


def reference_check():
    """Test the auditor against a prior paired persistent train_dev discovery panel."""
    routes = Routes()
    candidate = RUNS / 'memoir-candidate-arrival-20261203/closed/discovery'
    baseline = RUNS / 'memoir-loop-sr2-20261203/policy/discovery-guarded-mean-0.5'
    panels = read(baseline.parent / 'panels.json')['discovery']
    def episode_map(folder):
        data = [json.loads(l) for l in (folder / 'episodes.jsonl').read_text().splitlines()]
        rows = {row['instr_id']: row for row in data}
        require(len(data) == len(rows), 'Duplicate instruction')
        return rows
    comparison = read(candidate.parent / 'discovery-comparison.json')
    for name, digest in comparison['raw_sha256'].items():
        require(sha(candidate / name) == digest, f'Altered training panel: {name}')
    meta = read(candidate / 'complete.json')
    source = read(baseline / 'complete.json')
    for name in ('assets', 'horizon', 'max_pairs', 'seed', 'sampling', 'alpha', 'batch_size', 'adapter_sha256', 'member_ids_sha256'):
        require(source[name] == meta[name], 'Mismatched baseline ' + name)
    a, b = episode_map(baseline), episode_map(candidate)
    expected = {i for i, (s, t, _, _) in routes.tours.items() if panels.get(s) == t}
    require(a.keys() == b.keys() == expected and len(expected) == 477, 'Mismatched discovery scope')
    require(set(panels) <= routes.scenes['train_dev'], 'Wrong discovery scenes')
    stats = []
    predictions = read(candidate / 'predictions.json')
    require(len(predictions) == len({p['instr_id'] for p in predictions}) == len(b), 'Duplicate predictions')
    for pred in predictions:
        key = pred['instr_id']
        require((pred['scan'], pred['gt_path']) == routes.labels[key], 'Wrong GT identity')
        stats.append(routes.score(key, pred['trajectory'], b[key]))
    require(all(meta['assets'][f'connectivity/{scan}_connectivity.json'] == digest
                for scan, digest in routes.asset_hashes.items()), 'Panel graph mismatch')
    def summarize(rows):
        return dict(n=len(rows), successes=sum(int(r['success']) for r in rows),
                    sr=100 * sum(r['success'] for r in rows) / len(rows),
                    spl=100 * sum(r['spl'] for r in rows) / len(rows),
                    meters=sum(r['trajectory_lengths'] for r in rows) / len(rows))
    count = Counter((bool(a[i]['success']), bool(b[i]['success'])) for i in a)
    return dict(scope='Historical separate training-side control only', panels=panels, seed=meta['seed'],
                seed_repetitions=1, n_tours=len(panels),
                baseline_stored=summarize(list(a.values())), candidate_route_recomputed=summarize(stats),
                rescued=count[(False, True)], harmed=count[(True, False)], asset_sha256=routes.asset_hashes)


if __name__ == '__main__':
    print(json.dumps(reference_check(), ensure_ascii=False, indent=2))
