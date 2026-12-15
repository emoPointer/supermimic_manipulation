"""Choose open-hand Color Sort starts on the expert's second and third descents.

Use via `clab resets collect --task color_sort --num-envs 4 --per-category 4
--device cpu --out runs/sort.pt`. SI, iiwa_link_0, wxyz. The collector still
checks every selected snapshot independently before admitting a bank row.
"""

from collections import deque

from clab.rl.collect import _Captures, _join, _rows
from clab.rl.reset_validation import validate_detailed
from clab.tasks.color_sort import task


def select_approaches(env, name, category, candidates):
    """Try nearest to 6 cm first, never changing the seed or modifying a pose."""
    # A previously released cube can exceed the native rest limit after
    # restoring zero velocity. Its neighbours in time need their own hold.
    chosen = [options[0] for options in candidates]
    pending = list(range(len(chosen)))
    attempt = 0
    while pending:
        rows = _join([candidates[i][attempt] for i in pending])
        passed = validate_detailed(env, rows, category)["accepted"].tolist()
        retry, rejected = [], []
        for i, ok in zip(pending, passed, strict=True):
            row = candidates[i][attempt]
            if ok:
                chosen[i] = row
            else:
                rejected.append((int(row["seed"][0]), int(row["step"][0])))
                if attempt + 1 < len(candidates[i]):
                    retry.append(i)
        print(
            f"color_sort {name} hold {attempt + 1}: tested {len(pending)}, "
            f"rejected (seed, step) {rejected}",
            flush=True,
        )
        pending = retry
        attempt += 1
    # Exhausted paths retain their rejected first choice for the collector's
    # independent test. Never hide a missing row from acceptance statistics.
    return _join(chosen)


class ColorSortCaptures(_Captures):
    """Keep the last 16 measured poses before each later close command."""

    def __init__(self, env, expert, task_name, categories, seeds):
        self.approaches = {
            k: v for k, v in categories.items() if k in ("approach_1", "approach_2")
        }
        other = {k: v for k, v in categories.items() if k not in self.approaches}
        super().__init__(env, expert, task_name, other, seeds)
        self.ctx = expert.ctx
        self.windows = {
            name: [deque(maxlen=16) for _ in seeds] for name in self.approaches
        }

    def observe(self, previous, current, active, step):
        super().observe(previous, current, active, step)
        for name, category in self.approaches.items():
            ids = (active & (current == self.names.index(category.phase))).nonzero().flatten()
            if not len(ids):
                continue
            grasp, _ = task.grasp(self.ctx)
            distance = (self.ctx.position - grasp).norm(dim=1).cpu()
            fields = self.read(ids, current, step)
            del fields["world"]
            for i, world in enumerate(ids.tolist()):
                self.windows[name][world].append((float(distance[world]), fields, i))

    def successful(self, won):
        # Holds reset the entire simulator, so only start them after all
        # expert phases and native success checks have finished.
        result = super().successful(won)
        worlds = won.nonzero().flatten().tolist()
        if not worlds:
            return result
        for name, category in self.approaches.items():
            candidates = []
            for world in worlds:
                window = sorted(self.windows[name][world], key=lambda x: abs(x[0] - 0.06))
                options = [
                    _rows(fields, slice(i, i + 1))
                    for distance, fields, i in window
                    if 0.05 <= distance <= 0.08 and fields["gripper_goal"][i, 0] == 0
                ]
                assert options, f"No open {name} frame 5–8 cm from grasp for seed {self.seeds[world]}"
                candidates.append(options)
            result[name] = select_approaches(self.env, name, category, candidates)
        return result
