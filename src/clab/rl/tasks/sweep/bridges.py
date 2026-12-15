"""Select unfinished sweep starts from the expert's recorded 20 Hz trajectory.

Use via `clab resets collect --task sweep --per-category 4 --num-envs 4
--device cpu --out runs/sweep.pt`. Native control, success and the subsequent
hold check belong to the usual collector. Poses use iiwa_link_0, SI and wxyz.
"""

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.rl.collect import _Captures, _join, _rows
from clab.rl.reset_validation import validate_detailed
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
        # Two cubes can enter on pass zero. In that case the second entry
        # still belongs to pass zero. Anchor each start to its own pass.
        local = entries[(entries > full[0]) & (entries <= full[-1] + 1)]
        crossing = local[0] if len(local) else full[-1] + 1
        result[f"almost_stroke_{i}"] = int(line[(line - (crossing - 11)).abs().argmin()])
    last = ticks[pushing & (stroke == passes[-1])]
    result["mid_last_stroke"] = int(last[len(last) // 2])
    result["almost_swept"] = approach(entries[-1], 11)
    # One tick out, relaxing contact after restore can slide the last
    # corner across the tape without a push. Leave three commands instead.
    result["last_push"] = approach(entries[-1], 3)
    return result


def transfer_steps(inside, phase, names):
    """Keep the real lift and flight between consecutive unfinished passes."""
    open_ticks = (~inside.all(1)).nonzero().flatten()
    open_phase = phase[open_ticks]

    def during(name):
        return open_ticks[open_phase == names.index(name)]

    starts = [during(name) for name in PUSH_PHASES]
    passes = [k for k, line in enumerate(starts) if len(line)]
    first, last = passes[0], passes[-1]
    second = passes[min(1, len(passes) - 1)]
    initial = during("aim_0")
    result = {
        "transit_to_0": int(initial[len(initial) // 2]),
        "lowering_0": int(during("lower_0")[0]),
        "before_stroke_0": int(starts[first][0]),
        "before_stroke_1": int(starts[second][0]),
        "before_last_stroke": int(starts[last][0]),
    }
    # A marginal entry can slip back out during retraction. A later
    # unfinished push alone does not guarantee an unfinished transfer.
    transfers = []
    for k in passes[1:]:
        free = during(f"free_{k - 1}")
        lift = during(f"lift_{k - 1}")
        flight = during(f"aim_{k}")
        if len(free) and len(lift) and len(flight):
            transfers.append((free, lift, flight))
    if not transfers:
        # Single-pass solves have no transfer. Keep the last unfinished
        # push windows and first flight rather than an already solved pose.
        line = starts[first]
        for i in range(2):
            result[f"after_stroke_{i}"] = int(line[max(0, len(line) - (6 - 3 * i))])
            result[f"retract_{i}"] = int(initial[len(initial) * (i + 1) // 8])
            result[f"transit_to_{i + 1}"] = int(initial[len(initial) * (i + 1) // 3])
        return result

    # Two-stroke solves have only one real transfer. Split its lift and
    # flight between the two samples rather than duplicating the midpoint.
    shared = len(transfers) == 1
    for i in range(2):
        free, lift, flight = transfers[0 if shared else i]
        after = lift if i == 0 else free
        result[f"after_stroke_{i}"] = int(after[0])
        result[f"retract_{i}"] = int(lift[len(lift) // 2] if shared and i == 0 else flight[0])
        mid = len(flight) * (i + 1) // 3 if shared else len(flight) // 2
        result[f"transit_to_{i + 1}"] = int(flight[mid])
    return result


class SweepCaptures(_Captures):
    """Retain physical snapshots until per-world crossing order is known."""

    def __init__(self, env, expert, task_name, categories, seeds):
        self.bridges = [k for k, v in categories.items() if v.condition in ("pushing", "transfer")]
        other = {k: v for k, v in categories.items() if k not in self.bridges}
        super().__init__(env, expert, task_name, other, seeds)
        self.stroke = torch.full((len(self.names),), -1)
        self.first_aim = self.names.index("aim_0")
        for k, phase in enumerate(PUSH_PHASES):
            self.stroke[self.names.index(phase)] = k
        self.history = [[] for _ in seeds]

    def observe(self, previous, current, active, step):
        super().observe(previous, current, active, step)
        if not self.bridges:
            return
        ids = (active & (current >= self.first_aim)).nonzero().flatten()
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
        if not self.bridges:
            return rows
        chunks = {name: [] for name in self.bridges}
        for world in won.nonzero().flatten().tolist():
            path = self.history[world]
            inside = torch.stack([entry for _, _, entry, _ in path])
            phase = torch.stack([fields["phase"][i] for fields, i, _, _ in path])
            touch = torch.stack([hit for _, _, _, hit in path])
            steps = bridge_steps(inside, self.stroke[phase], touch)
            if not steps:
                continue
            steps.update(transfer_steps(inside, phase, self.names))
            for name in self.bridges:
                fields, i, _, _ = path[steps[name]]
                row = _rows(fields, slice(i, i + 1))
                row.pop("world")
                chunks[name].append(row)
        return rows | {name: _join(batch) for name, batch in chunks.items() if batch}

    def select_last_push(self, rows):
        """Resolve excess penetration without changing the held pose or tolerance."""
        check = validate_detailed(self.env, rows, "last_push")
        retry = check["penetrated"] & ~check["stopped"] & ~check["condition_failed"]
        for j in retry.nonzero().flatten().tolist():
            seed, step = int(rows["seed"][j]), int(rows["step"][j])
            world = int((self.seeds == seed).nonzero()[0, 0])
            path = self.history[world]
            start, index, _, _ = path[0]
            k = step - int(start["step"][index])
            # Stay on the same push, strictly between the nominal 3-step
            # and 11-step starts. A later pose can coast across on restore.
            for fields, i, inside, _ in reversed(path[max(0, k - 7) : k]):
                if fields["phase"][i] != rows["phase"][j] or inside.all():
                    continue
                option = _rows(fields, slice(i, i + 1))
                if validate_detailed(self.env, option, "last_push")["accepted"].item():
                    for key, value in rows.items():
                        value[j] = option[key][0]
                    break
            # If no neighbour passes, leave the rejected row for the
            # collector's independent hold and rejection accounting.
            print(
                f"sweep last_push seed {seed}: penetration at step {step}, "
                f"collector will test step {int(rows['step'][j])}",
                flush=True,
            )
