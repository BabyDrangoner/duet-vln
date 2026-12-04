"""Frozen Loop 6004 full-train decision collection and one-shot residual navigation evaluation."""
import argparse
from collections import Counter, defaultdict
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time

import torch

from stop_module import load_adapter, stop_features, stop_margin


def check(test, message):
    if not test:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    os.replace(tmp, path)


def feature_digest(path, expected, receipt_path, file_sha):
    # Reuse a previous full-byte verification only for the exact file version.
    # All other assets, and any changed / unrecognized file version, are rehashed.
    def fingerprint():
        attributes = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
        stat = path.stat()
        return {key: getattr(stat, key) for key in attributes}

    before = fingerprint()
    try:
        receipt = read(receipt_path)
    except (OSError, ValueError):
        receipt = None
    if (isinstance(receipt, dict) and receipt.get('path') == str(path.resolve())
            and receipt.get('stat') == before and receipt.get('sha256') == expected):
        event('STOP_FEATURE_VERIFIED', method='previous_full_read_same_file_identity', path=str(path))
        return expected
    actual = file_sha(path)
    check(before == fingerprint(), 'Feature file changed during full-byte verification')
    event('STOP_FEATURE_VERIFIED', method='full_read', path=str(path))
    return actual


def event(name, **values):
    print(name, json.dumps(values, ensure_ascii=False, allow_nan=False), flush=True)


class Decisions:
    def __init__(self, directory, adapter=None, teacher=None):
        self.directory = directory
        self.adapter = adapter
        self.teacher = teacher
        self.seen = set()
        self.sampled = set()
        self.keep = []
        self.stats = Counter()
        self.by_id = defaultdict(Counter)
        self.shard = 0
        self.buffers = defaultdict(list)
        self.buffer_size = 0

    def begin(self, obs):
        self.keep = []
        for ob in obs:
            instr = ob['instr_id']
            self.keep.append(instr not in self.seen)
            self.seen.add(instr)

    def adjust(self, logits, nav_outs):
        # Only inference-visible quantities cross this interface.
        available = torch.isfinite(logits[:, 1:]).any(dim=1)
        if not available.any():
            return logits
        result = logits.clone()
        state = nav_outs['gmap_embeds'][available, 0]
        delta = self.adapter(stop_features(logits[available], state))
        check(delta.shape == result[available, 0].shape and torch.isfinite(delta).all(), 'Invalid STOP residual')
        result[available, 0] += delta.to(logits.dtype)
        return result

    def record(self, agent, t, obs, ended, inputs, outputs, logits):
        valid = (~ended & torch.isfinite(logits[:, 1:]).any(dim=1)).tolist()
        rows = [i for i, available in enumerate(valid) if available and self.keep[i]]
        if not rows:
            return
        # Target labels and the offline teacher live here, after the action scores were computed.
        exact, distances = [], []
        for i in rows:
            ob = obs[i]
            goal, cur = ob['gt_path'][-1], ob['viewpoint']
            exact.append(goal == cur)
            distances.append(agent.env.shortest_distances[ob['scan']][cur][goal])
        margins = stop_margin(logits[rows])
        if self.adapter is not None:
            stops = (margins >= 0).tolist()
            for i, stop, goal, distance in zip(rows, stops, exact, distances):
                counts = self.by_id[obs[i]['instr_id']]
                counts['decisions_with_legal_move'] += 1
                counts['outside_opportunities'] += int(distance >= 3)
                counts['outside_stop'] += int(stop and distance >= 3)
                counts['exact_goal_opportunities'] += int(goal)
                counts['exact_goal_stop'] += int(goal and stop)
            return
        target = torch.zeros_like(margins)
        if any(exact):
            # The author's navigation layers score the actual student's observation, graph,
            # experience, text, candidate menu and world-model features. No second environment,
            # memory rollout, dropout, or stochastic world-model forward is involved.
            teacher_out = self.teacher(agent.vln_bert.vln_bert, inputs)
            goal_rows = [i for i, g in zip(rows, exact) if g]
            goal_positions = [j for j, g in enumerate(exact) if g]
            check(torch.equal(torch.isfinite(teacher_out[goal_rows]), torch.isfinite(logits[goal_rows])),
                  'Teacher/student legal menus differ')
            target[goal_positions] = stop_margin(teacher_out[goal_rows])
        ids = [obs[i]['instr_id'] for i in rows]
        self.sampled.update(ids)
        features = stop_features(logits[rows], outputs['gmap_embeds'][rows, 0])
        tensors = dict(features=features, base_margin=margins, teacher_margin=target,
                       goal_distance=torch.tensor(distances), exact_goal=torch.tensor(exact))
        for key, value in tensors.items():
            self.buffers[key].append(value.detach().cpu())
        self.buffers['instr_id'].extend(ids)
        self.buffers['step'].extend([t] * len(ids))
        self.buffer_size += len(rows)
        self.stats['rows'] += len(rows)
        self.stats['exact_goal'] += sum(exact)
        self.stats['teacher_stop_student_move'] += int(((target >= 0) & (margins < 0) &
                                                        torch.tensor(exact, device=target.device)).sum())
        if self.buffer_size >= 2048:
            self.flush()

    def flush(self):
        if not self.buffer_size:
            return
        values = {k: torch.cat(v) for k, v in self.buffers.items() if k not in ('instr_id', 'step')}
        values.update(instr_id=self.buffers['instr_id'], step=torch.tensor(self.buffers['step']))
        target = self.directory / f'shard-{self.shard:04}.pt'
        tmp = target.with_suffix('.partial')
        torch.save(values, tmp)
        os.replace(tmp, target)
        self.shard += 1
        self.buffers.clear()
        self.buffer_size = 0


def install(agent_class, decision, mode):
    original = agent_class.rollout
    source = textwrap.dedent(inspect.getsource(original))
    check(hashlib.sha256(source.encode()).hexdigest() == '1d23f1709f528fc22e10284324577507c066a95f0dc68e02ef732a825d2d736c',
          'Rollout implementation changed')
    begin = '    batch_size = cnt\n'
    boundary = '        nav_probs = torch.softmax(nav_logits, 1)'
    check(source.count(begin) == source.count(boundary) == 1, 'Rollout decision boundary changed')
    source = source.replace(begin, begin + '    _decisions.begin(obs)\n')
    hook = '        nav_logits = _decisions.adjust(nav_logits, nav_outs)\n' if mode == 'evaluate' else ''
    hook += '        _decisions.record(self, t, obs, ended, nav_inputs, nav_outs, nav_logits)\n'
    namespace = dict(original.__globals__, _decisions=decision)
    exec(compile(source.replace(boundary, hook + boundary), __file__ + ':rollout', 'exec'), namespace)
    agent_class.rollout = namespace['rollout']


def main(args):
    from stop_module import __file__ as module_file
    root, output, datasets = (p.expanduser().resolve() for p in (args.training_root, args.output, args.datasets))
    snapshot = args.snapshot.resolve()
    adapter_path = args.adapter.resolve() if args.adapter else None
    receipt = args.access_receipt.resolve() if args.access_receipt else None
    source = root / 'Memoir'
    sys.path[:0] = [str(source), str(source / 'scripts'), str(args.compose_dir.resolve())]
    os.chdir(source)
    from compose import compose_arm, file_sha, load
    from drama_ir2r import author_args, configure_numerics, NUMERICS, digest
    from drama_pretrain import code_manifest, runtime_identity, seed_all
    from loop_pretrain_evaluate import json_safe
    from colab_full_ir2r import tour_coverage
    from nav_src.envs.r2r.data_utils import construct_instrs
    from nav_src.envs.r2r.iter_env import IR2RNavBatch
    from nav_src.iter_nav.agent_ir2r import GMapNavAgent
    from utils.data import ImageFeaturesDB

    evaluate = args.mode == 'evaluate'
    check(os.environ.get('PYTHONHASHSEED') == '0' and torch.cuda.is_available(), 'Expected CUDA and PYTHONHASHSEED=0')
    if evaluate:
        check(not args.probe_rollouts and args.batch_size == 2 and adapter_path and receipt,
              'Expected a complete registered B2 validation with a trained adapter')
        reg = read(receipt)
        required = dict(access_id='STOP20261203-U01', split='val_unseen', seed=0, batch_size=2,
                        horizon=5, max_pairs=10, episodes=2349, adapter_sha256=file_sha(adapter_path))
        check(all(reg.get(k) == v for k, v in required.items()), 'Wrong validation registration')
    else:
        check(not receipt and not adapter_path, 'Training collection is always unmodified full-train')
    output.mkdir(exist_ok=True, parents=True)
    check(not any(output.iterdir()), 'Output directory must be empty')
    started = time.monotonic()
    configure_numerics({'numerics': NUMERICS})
    identity = read(root / 'run/ir2r-b2/identity.json')
    contract = identity['contract']
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    check(head == contract['source_commit'] == 'b2010464ace2b14bb57539f1bdf4488971ae4c54'
          and code_manifest() == contract['source_files'] and runtime_identity() == contract['runtime'],
          'Frozen model source or numerics changed')
    seed_all(0)
    config = author_args(dict(datasets=str(datasets), run_dir=str(output), seed=0, batch_size=args.batch_size),
                         contract['architecture'])
    config.drama_loop_iterations = 2
    config.max_pairs, config.look_ahead_steps = 10, 5
    split = 'val_unseen' if evaluate else 'train'
    check(config.fusion not in ('global', 'local') and config.extended_memory and config.exp_fusion == 'similarity',
          'Expected author dynamic fusion and extended memory')
    r2r = datasets / 'R2R'
    ann = f'annotations/R2R_{split}_enc.json'
    tours = read(r2r / 'tours_iVLN.json')[split]
    feature = Path(config.img_ft_file).relative_to(r2r).as_posix()
    names = [ann, 'tours_iVLN.json'] + [f'connectivity/{s}_connectivity.json' for s in sorted(tours)]
    assets = {name: file_sha(r2r / name) for name in names}
    assets[feature] = feature_digest(r2r / feature, contract['assets'][feature],
                                     output.parent / 'evidence' / 'feature-verified.json', file_sha)
    check(all(value == contract['assets'][key] for key, value in assets.items()), 'Dataset assets changed')
    raw = construct_instrs(config.anno_dir, 'r2r', [split], 'bert', config.max_instr_len)
    coverage = tour_coverage(raw, tours)
    check(tuple(coverage[k] for k in ('scans','tours','annotation_instructions','effective_tour_instructions'))
          == ((11,33,2349,2349) if evaluate else (61,183,14039,14025)), 'Changed official tour coverage')
    ids = {i for ts in tours.values() for tour in ts for i in tour}
    env = IR2RNavBatch(ImageFeaturesDB(config.img_ft_file, config.image_feat_size), raw,
                       config.connectivity_dir, tours, num_robots=1, batch_size=args.batch_size,
                       angle_feat_size=config.angle_feat_size, seed=0, name=split)
    model_state, composition = compose_arm(root, snapshot, 'post_post')
    write(output / 'composition.json', composition)
    teacher_sha = composition['source_partition_sha256']['initial']['navigation']
    agent = GMapNavAgent(config, env, rank=0)
    model = agent.vln_bert.vln_bert
    model.load_state_dict(model_state, strict=True)
    del model_state
    model.requires_grad_(False)
    config.initialize_drama_world = False
    adapter, teacher = None, None
    if evaluate:
        adapter = load_adapter(adapter_path, device='cuda',
                               expected_base_sha256=composition['composite_tensor_state_sha256'])
    else:
        # Only the seven original modules referenced by forward_navigation_per_step
        # need a second copy. Reuse the frozen student's model for the stateless call.
        original = load(root / 'initial/full-model.pt')
        prefixes = ('global_encoder.', 'local_encoder.', 'exp_encoder.', 'global_sap_head.',
                    'local_sap_head.', 'exp_sap_head.', 'sap_router.')
        weights = {k: v.cuda() for k, v in original.items() if k.startswith(prefixes)}
        check(all(any(k.startswith(prefix) for k in weights) for prefix in prefixes), 'Missing author scorer component')
        del original

        def teacher(model, inputs):
            batch = defaultdict(lambda: None, inputs)
            return torch.func.functional_call(model, weights, ('navigation', batch))['fused_logits']

    decisions = Decisions(output, adapter, teacher)
    install(GMapNavAgent, decisions, args.mode)
    traced = GMapNavAgent.rollout
    last_report = 0
    rollouts = 0
    def progress(*p, **kw):
        nonlocal last_report, rollouts
        batch = traced(agent, *p, **kw)
        rollouts += 1
        now = time.monotonic()
        if now - last_report >= 30:
            event('STOP_NAV_PROGRESS', mode=args.mode, split=split, completed=len(decisions.seen),
                  total=len(ids), rows=decisions.stats['rows'], positives=decisions.stats['teacher_stop_student_move'],
                  rollouts=rollouts, peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20),
                  elapsed_seconds=round(now-started))
            last_report = now
        return batch
    agent.rollout = progress
    seed_all(0)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        agent.test(use_dropout=False, feedback='argmax', extended_memory=True, iters=args.probe_rollouts or None)
    torch.cuda.synchronize()
    resource = dict(batch_size=args.batch_size, gpu=torch.cuda.get_device_name(),
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                    elapsed_seconds=round(time.monotonic()-started, 2))
    if args.probe_rollouts:
        write(output / 'probe.json', dict(**resource, instructions=len(decisions.seen), rows=decisions.stats['rows']))
        event('STOP_PROBE_COMPLETE', **resource)
        return
    check(decisions.seen == set(agent.results) == ids, 'Incomplete native instruction coverage')
    decisions.flush()
    if evaluate:
        preds = agent.get_results()
        metrics, individual = env.eval_metrics(preds)
        write(output / 'predictions.json', json_safe(preds))
        metrics = json_safe({k:v for k,v in metrics.items() if not k.startswith('fut_')})
        write(output / 'metrics.json', metrics)
        check([p['instr_id'] for p in preds] == list(individual['instr_id']), 'Invalid episode ordering')
        keys = ('instr_id','scan','success','oracle_success','spl','nav_error','oracle_error',
                'trajectory_lengths','trajectory_steps','action_steps','nDTW','SDTW','CLS')
        with (output / 'episodes.jsonl').open('x') as f:
            for n in range(len(preds)):
                row = json_safe({k:individual[k][n] for k in keys})
                row.update(decisions.by_id[row['instr_id']])
                print(json.dumps(row, allow_nan=False), file=f)
        counts = sum(decisions.by_id.values(), Counter())
        write(output / 'decision-summary.json', counts)
    else:
        check(decisions.sampled == ids, 'Some training instructions emitted no trainable decision')
    record = dict(mode=args.mode, split='val_unseen' if evaluate else 'full_train', **resource, coverage=coverage,
                  expected_instructions=len(ids), completed_instructions=len(decisions.seen),
                  sampled_instructions=len(decisions.sampled), decision_counts=dict(decisions.stats),
                  shards=decisions.shard, member_ids_sha256=digest(sorted(ids)),
                  runner_sha256=file_sha(__file__), stop_module_sha256=file_sha(module_file),
                  source_commit=head, assets=assets, base_sha256=composition['composite_tensor_state_sha256'],
                  teacher_sha256=teacher_sha, adapter_sha256=file_sha(adapter_path) if evaluate else None)
    write(output / 'complete.json', record)
    event('STOP_NAV_COMPLETE', **resource, instructions=len(ids), decisions=dict(decisions.stats))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('collect','evaluate'), required=True)
    for name in ('training-root','snapshot','datasets','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--batch-size', type=int, required=True)
    parser.add_argument('--probe-rollouts', type=int, default=0)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--access-receipt', type=Path)
    parser.add_argument('--compose-dir', type=Path, default=Path('/home/xxl/runs/memoir-loop-policy-wm-2x2-20261130/weights'))
    main(parser.parse_args())
