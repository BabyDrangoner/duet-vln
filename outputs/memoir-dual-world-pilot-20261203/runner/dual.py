"""Execute two native Memoir inference branches on a single simulator trajectory."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import inspect
import random
import textwrap

import numpy as np
import torch


ROLLOUT_SHA = '1d23f1709f528fc22e10284324577507c066a95f0dc68e02ef732a825d2d736c'


def require(test, message):
    if not test:
        raise ValueError(message)


@dataclass
class Vote:
    step: int
    identity: tuple
    ended: tuple
    no_move: tuple
    menus: list
    scores: torch.Tensor


def vote_packet(t, obs, ended, inputs, menus, scores):
    return Vote(t, tuple((o['scan'], o['instr_id'], o['viewpoint'], o['viewIndex']) for o in obs),
                tuple(bool(x) for x in ended.tolist()),
                tuple(bool(x) for x in inputs['no_vp_left']), menus, scores)


def legal_menu(menu, scores):
    require(scores.ndim == 1 and len(menu) <= scores.numel(), 'Invalid padded menu')
    require(torch.isfinite(scores[0]).item() and menu[0] is None, 'Invalid STOP')
    require(not torch.isnan(scores).any().item() and not torch.isposinf(scores).any().item(), 'Bad action score')
    valid = scores.isfinite().nonzero().flatten().tolist()
    require(all(i < len(menu) for i in valid), 'Finite score on padding')
    keys = [menu[i] for i in valid]
    require(len(set(keys)) == len(keys) and all(isinstance(k, str) for k in keys[1:]), 'Ambiguous action IDs')
    return dict(zip(keys, valid))


def fuse(main, shadow, max_steps, counts, primary_only):
    require((main.step, main.identity, main.ended) == (shadow.step, shadow.identity, shadow.ended),
            'Branches differ on observed pose, instruction, step or ended mask')
    require(main.scores.shape[0] == shadow.scores.shape[0] == len(main.identity), 'Batch mismatch')
    actions = []
    for i, done in enumerate(main.ended):
        if done or main.no_move[i] or main.step + 1 == max_steps:
            actions.append(None)
            continue
        a = main.scores[i].float()
        b = shadow.scores[i].float()
        idx_a, idx_b = legal_menu(main.menus[i], a), legal_menu(shadow.menus[i], b)
        keys = list(idx_a)
        lp_a = a[list(idx_a.values())].log_softmax(0)
        if idx_a.keys() == idx_b.keys() and not shadow.no_move[i] and not primary_only:
            lp_b = b[[idx_b[k] for k in keys]].log_softmax(0)
            best = ((lp_a + lp_b) * .5).argmax().item()
            counts['common_menu'] += 1
        else:
            best = lp_a.argmax().item()
            counts['primary_or_fallback'] += 1
        actions.append(keys[best])
    return actions


def verify_shadow_step(graph, origin, action, segment):
    require(graph.shared, 'Expected native shared long-term graph')
    if action is None:
        require(segment is None, 'STOP cannot traverse a new segment')
        return
    require(segment and segment[-1] == action and graph.graph_pool.path(origin, action) == segment,
            'Shadow long-term observed topology and executed physical path disagree')


def replace_once(text, src, dst):
    require(text.count(src) == 1, f'Unrecognized native rollout anchor {src[:60]}')
    return text.replace(src, dst)


def generator_source(original):
    source = textwrap.dedent(original)
    require(hashlib.sha256(source.encode()).hexdigest() == ROLLOUT_SHA, 'Unexpected native rollout')
    source = replace_once(source, 'raw_obs, tour_start = self.env.reset()', "raw_obs, tour_start = yield ('reset', None)")
    softmax = '        nav_probs = torch.softmax(nav_logits, 1)'
    source = replace_once(source, softmax,
        "        nav_logits = _adjust(nav_logits, nav_outs)\n" + softmax +
        "\n        agreed = yield ('vote', _packet(t, obs, ended, nav_inputs, nav_vpids, nav_logits))")
    a, b = '        # Determinate the next navigation viewpoint', '        last_vps ='
    require(source.count(a) == source.count(b) == 1, 'Action boundary changed')
    source = source[:source.index(a)] + (
        "        cpu_a_t = list(agreed)\n"
        "        for i, action in enumerate(cpu_a_t):\n"
        "            if action is None:\n"
        "                just_ended[i] = True\n\n") + source[source.index(b):]
    source = replace_once(source,
        'raw_obs = self.make_equiv_action(cpu_a_t, raw_obs, t, robot_id_map, traj)',
        "raw_obs, segments = yield ('step', (cpu_a_t, raw_obs, t, robot_id_map, traj))\n"
        "        if _is_shadow:\n"
        "            for i, (row, segment) in enumerate(zip(traj, segments)):\n"
        "                _verify_step(self.gmaps[gmap_id_map[i]], last_vps[i], cpu_a_t[i], segment)\n"
        "                if segment is not None:\n"
        "                    row['path'].append(list(segment))")
    # Native short-term teacher diagnostics can lack a forced waypoint even though both
    # graph pools contain the traversed physical edges. None of these flags affect argmax.
    source = replace_once(source,
        '            if not ended[i]:\n                target_path =',
        '            target_path = pred_path = []\n            if not ended[i] and not _is_shadow:\n                target_path =')
    source = replace_once(source,
        "aux_path = self.gmaps[gmap_id].path(last_vps[i], ob['viewpoint'], robot_id)[:-1]",
        "aux_path = ((segments[i] or []) if _is_shadow else self.gmaps[gmap_id].path(last_vps[i], ob['viewpoint'], robot_id))[:-1]")
    source = replace_once(source, '    # oracle phase-2\n    with torch.inference_mode():\n        if extended_memory and (not self.env.check_reach()):',
        "    # oracle phase-2\n    reached = yield ('tour_end', None)\n    with torch.inference_mode():\n"
        "        if extended_memory and (not reached):")
    return source


def capture_rng():
    cuda = torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), cuda


def restore_rng(state):
    py, np_state, cpu, cuda = state
    random.setstate(py)
    np.random.set_state(np_state)
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state(cuda)


class ShadowRNG:
    def __init__(self):
        self.state = capture_rng()

    def send(self, generator, value):
        main = capture_rng()
        try:
            restore_rng(self.state)
            return advance(generator, value)
        finally:
            self.state = capture_rng()
            restore_rng(main)


def advance(generator, value):
    try:
        return generator.send(value)
    except StopIteration as end:
        return 'finished', end.value


def install(primary, shadow, adjust_primary, primary_only=False):
    require(primary.env is shadow.env, 'A single simulator must serve both policies')
    require(primary.args.share_graph and shadow.args.share_graph, 'Expected native shared pool within each branch')
    require(primary.args.fusion == shadow.args.fusion == 'dynamic', 'Expected dynamic global menu')
    require(primary.args.max_action_len == shadow.args.max_action_len, 'Mismatched step caps')
    text = generator_source(inspect.getsource(type(primary).rollout))
    require(inspect.getsource(type(primary).rollout) == inspect.getsource(type(shadow).rollout), 'Native variant mismatch')
    def make_native(agent, adjust, is_shadow):
        ns = dict(type(agent).rollout.__globals__, _packet=vote_packet, _adjust=adjust, _is_shadow=is_shadow, _verify_step=verify_shadow_step)
        exec(compile(text, __file__+':rollout', 'exec'), ns)
        return ns['rollout']
    main_forward = make_native(primary, adjust_primary, False)
    shadow_forward = make_native(shadow, lambda scores, outputs: scores, True)
    shadow.feedback = 'argmax'
    primary.vln_bert.eval()
    shadow.vln_bert.eval()
    counts = Counter()
    rng = None

    def rollout(train_ml=None, reset=True, extended_memory=True):
        nonlocal rng
        require(train_ml is None and primary.feedback == 'argmax' and extended_memory, 'Inference contract changed')
        if rng is None:
            rng = ShadowRNG()
        m = main_forward(primary, train_ml, reset, extended_memory)
        s = shadow_forward(shadow, train_ml, reset, extended_memory)
        value = None
        try:
            while True:
                kind, first = advance(m, value)
                other, second = rng.send(s, value)
                require(kind == other, f'Lagging shadow branch {kind} vs {other}')
                if kind == 'reset':
                    value = primary.env.reset()
                elif kind == 'vote':
                    value = fuse(first, second, primary.args.max_action_len, counts, primary_only)
                elif kind == 'step':
                    actions, raw_obs, t, rmap, traj = first
                    require(actions == second[0] and t == second[2] and raw_obs is second[1],
                            'Branches did not request identical actions on the same observation')
                    observed = primary.make_equiv_action(actions, raw_obs, t, rmap, traj)
                    segments = [list(traj[i]['path'][-1]) if a is not None else None for i,a in enumerate(actions)]
                    value = observed, segments
                elif kind == 'tour_end':
                    value = primary.env.check_reach()
                elif kind == 'finished':
                    require([r['instr_id'] for r in first] == [r['instr_id'] for r in second], 'Branch return mismatch')
                    return first
                else:
                    raise RuntimeError(f'Unknown rollout event {kind}')
        finally:
            m.close()
            s.close()
    primary.rollout = rollout
    return counts
