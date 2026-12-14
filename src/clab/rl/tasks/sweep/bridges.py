"""Select unfinished sweep starts from the expert's recorded 20 Hz trajectory.

Use via `clab resets collect --task sweep --per-category 4 --num-envs 4
--device cpu --out runs/sweep.pt`. Native control, success and the subsequent
hold check belong to the usual collector. Poses use iiwa_link_0, SI and wxyz.
"""

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.rl.collect import _Captures, _join, _rows
from clab.rl.tasks.sweep import geometry as geo
from clab.rl.tasks.sweep.binding import PUSH_PHASES, SweepMeasurements
from clab.tasks.sweep.task import CUBES


def bridge_steps(inside, stroke, touch):
    """Index pre-action states. Stroke is k or -1. Touch means contact outside the tape."""
    # A neighbour can be dislodged again. Count each cube's *final* entry,
    # not a transient crossing or the end of the scripted travel.
    ticks = torch.arange(len(stroke))
    entries = ((ticks[:, None] + 1) * ~inside).amax(0).sort().values
    pushing = (stroke >= 0) & ~inside.all(1)
    passes = stroke[pushing].unique_consecutive()
    if not len(passes):
        return {}

    def approach(entry, lead):
        # Short pushes can start less than eleven ticks from the line.
        # Stay in the same push even when another stroke was closer in time.
        before = ticks[pushing & (ticks < entry)]
        if not len(before):
            # An incidental entry during lowering has no earlier sweep.
            # The first unfinished push is then the closest eligible state.
            return int(ticks[pushing][0])
        line = before[stroke[before] == stroke[before[-1]]]
        return int(line[(line - (entry - lead)).abs().argmin()])

    result = {}
    for i in range(2):
        # A single long stroke can sweep all three cubes. In that case both
        # nominal strokes must use that real pass, never a skipped phase.
        k = passes[min(i, len(passes) - 1)]
        line = ticks[pushing & (stroke == k)]
        # The initial command targets the current pose. Wait for real
        # contact unless the cube entered indirectly in this short pass.
        contact = line[touch[line]]
        result[f"touch_stroke_{i}"] = int(contact[0] if len(contact) else line[0])
        # Keep the original elapsed midpoint unless it already solved the task.
        full = ticks[stroke == k]
        midpoint = full[len(full) // 2]
        result[f"mid_stroke_{i}"] = int(line[(line - midpoint).abs().argmin()])
        result[f"almost_stroke_{i}"] = approach(entries[i], 11)
    last = ticks[pushing & (stroke == passes[-1])]
    result["mid_last_stroke"] = int(last[len(last) // 2])
    result["almost_swept"] = approach(entries[-1], 11)
    # One tick out, relaxing contact after restore can slide the last
    # corner across the tape without a push. Leave three commands instead.
    result["last_push"] = approach(entries[-1], 3)
    return result


class SweepCaptures(_Captures):
    """Retain physical snapshots until per-world crossing order is known."""

    def __init__(self, env, expert, task_name, categories, seeds):
        self.pushes = [k for k, v in categories.items() if v.condition == "pushing"]
        other = {k: v for k, v in categories.items() if k not in self.pushes}
        super().__init__(env, expert, task_name, other, seeds)
        self.stroke = torch.full((len(self.names),), -1)
        self.first_push = self.names.index(PUSH_PHASES[0])
        for k, phase in enumerate(PUSH_PHASES):
            self.stroke[self.names.index(phase)] = k
        self.history = [[] for _ in seeds]

    def observe(self, previous, current, active, step):
        super().observe(previous, current, active, step)
        if not self.pushes:
            return
        ids = (active & (current >= self.first_push)).nonzero().flatten()
        if not len(ids):
            return
        square = self.env.scene["square"].data
        margin, _ = geo.placement(
            *SweepMeasurements.cubes(self.env),
            square.root_link_pos_w,
            matrix_from_quat(square.root_link_quat_w),
        )
        # Sensors describe the current boundary, before sending the next
        # command. A brush against a cube already inside does not count.
        contact = torch.stack(
            [self.env.scene[f"broom_{k}"].data.found.flatten(1).any(1) for k in CUBES], 1
        )
        touch = (contact & (margin < 0)).any(1).cpu()
        inside = (margin >= 0).cpu()
        fields = self.read(ids, current, step)
        for i, world in enumerate(ids.tolist()):
            self.history[world].append((fields, i, inside[world], touch[world]))

    def successful(self, won):
        rows = super().successful(won)
        if not self.pushes:
            return rows
        chunks = {name: [] for name in self.pushes}
        for world in won.nonzero().flatten().tolist():
            path = self.history[world]
            inside = torch.stack([entry for _, _, entry, _ in path])
            phase = torch.stack([fields["phase"][i] for fields, i, _, _ in path])
            touch = torch.stack([hit for _, _, _, hit in path])
            steps = bridge_steps(inside, self.stroke[phase], touch)
            if not steps:
                continue
            for name in self.pushes:
                fields, i, _, _ = path[steps[name]]
                row = _rows(fields, slice(i, i + 1))
                row.pop("world")
                chunks[name].append(row)
        return rows | {name: _join(batch) for name, batch in chunks.items() if batch}
