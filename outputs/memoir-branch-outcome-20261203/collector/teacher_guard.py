"""Retain the author's ignore label when its optional teacher has no selectable candidate."""
import hashlib
import inspect
import textwrap

TEACHER_SHA='ce7fcb48adea990e25c5c0b87c13d8f9f78d9dca34ecf4d2456a038a13cb829b'
def install_teacher_guard(agent_type,on_empty):
    original=agent_type._teacher_action_r4r
    code=textwrap.dedent(inspect.getsource(original))
    assert hashlib.sha256(code.encode()).hexdigest()==TEACHER_SHA
    match='if self.args.teacher_aug:'
    assert code.count(match)==1
    def allowed(agent, min_idx, vpids, masks, i, t, obs):
        if not agent.args.teacher_aug or min_idx!=agent.args.ignoreid:
            return agent.args.teacher_aug
        assert agent.feedback=='argmax' and all(masks is not None and bool(masks[i][j])
                   for j in range(1,len(vpids[i]))), 'Undefined teacher label despite eligible action'
        on_empty(dict(instr_id=obs[i]['instr_id'],step=int(t),slot=int(i),current=obs[i]['viewpoint']))
        return False
    ns=dict(original.__globals__,_allowed_teacher=allowed)
    code=code.replace(match,'if _allowed_teacher(self, min_idx, vpids, visited_masks, i, t, obs):')
    exec(compile(code,'<empty_teacher_diagnostic>','exec'),ns)
    agent_type._teacher_action_r4r=ns['_teacher_action_r4r']

def protect_generated_source(code):
    before="target_path = self.gmaps[gmap_id].graph[robot_id].path(last_vps[i], target_names[i])"
    assert code.count(before)==1
    return code.replace(before,before+" if target_names[i] is not None else []")
