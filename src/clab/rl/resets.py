"""Capture expert states and reset selected worlds to live layouts or bank rows.

Use `EventTermCfg(func=ResetFromBank, mode="reset", params=dict(task=task,
bank_path=path, category=None, seed=0))` for uniform training categories.
Training prefetches mixed-category rows, including fresh native layouts.
Set the category to a scalar or a vector in world order to force starts.
Fix category zero and call `reset_episodes(env, seeds)` for native seeded layouts.
Bank categories start at one, in file order. In fixed-category evaluation an
explicit seed selects its row modulo the category size. `restore(env, ids, rows)`
also restores snapshots in the collector's native impedance environment.

Physical qpos, qvel, tendon angles and fixture poses use SI units, iiwa_link_0
and wxyz. Snapshots retain recorded velocities; every restored episode starts at rest.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

from clab.cell.names import HOME_POSE_DEG
from clab.control.actions import arm_term
from clab.env.make import EPISODE_SEEDS, _reset

_POSE_FIELDS = ("qpos", "mocap_pos", "mocap_quat")
_MIN_LAYOUT_BATCH = 128


def _in_background(function, *args):
    """A single submission whose worker also exits if the environment is closed."""
    producer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clab-layout")
    future = producer.submit(function, *args)
    producer.shutdown(wait=False)
    return future


def capture_episode_context(env) -> None:
    """Remember the knob's initial stripe angle for the expert's signed turn [rad]."""
    if "knob" in env.scene.entities:
        env.extras["knob_start_q"] = env.scene["knob"].data.joint_pos[:, 0].clone()


def snapshot(env, ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """Gather independent rows on the simulation device at a policy-step boundary."""
    data, arm = env.sim.data, arm_term(env)
    fields = {key: getattr(data, key) for key in (*_POSE_FIELDS, "qvel")}
    fields.update(gripper_goal=arm._gripper_goal, gripper_target=arm._gripper_target)
    if "knob" in env.scene.entities:
        fields["knob_start_q"] = env.extras["knob_start_q"]
    rows = {key: value.index_select(0, ids) for key, value in fields.items()}
    if "drawer" in env.scene.entities:
        from clab.rl.tasks.drawer.binding import capture_process

        rows["drawer_process"] = capture_process(env, ids)
    return rows


def _write_poses(env, ids, rows):
    data = env.sim.data
    for key in _POSE_FIELDS:
        getattr(data, key)[ids] = rows[key].to(env.device)
    data.qvel[ids] = 0
    if "knob_start_q" in rows:
        if "knob_start_q" not in env.extras:
            capture_episode_context(env)
        env.extras["knob_start_q"][ids] = rows["knob_start_q"].to(env.device)


def restore_gripper(env, ids, goal, target, *, bank=None):
    """Install saved tendon angles and seed the binary gripper action history for these worlds."""
    arm, actions = arm_term(env), env.action_manager
    arm._gripper_goal[ids] = goal
    arm._gripper_target[ids] = target
    env.scene["robot"].set_tendon_len_target(target, tendon_ids=arm.tendon_ids, env_ids=ids[:, None])
    grip = torch.where(goal[:, 0] == arm.cfg.gripper_open, 1.0, -1.0)
    if bank is not None:
        grip = grip * bank  # Native starts have empty action history.
    for history in (arm.raw_action, actions.action, actions.prev_action, actions.prev_prev_action):
        history[ids, 6] = grip


def restore(env, ids: torch.Tensor, rows: dict[str, torch.Tensor]) -> None:
    """Restore snapshots for a native expert validation hold, including its controller."""
    ids = ids.to(env.device)
    env.sim.reset(ids)
    env.scene.reset(ids)
    _write_poses(env, ids, rows)
    if "drawer_process" in rows:
        from clab.rl.tasks.drawer.binding import restore_process

        restore_process(env, ids, rows["drawer_process"])
    env.action_manager.reset(ids)
    arm = arm_term(env)
    posture = arm.controller.posture
    posture[ids] = posture.new_tensor(HOME_POSE_DEG).deg2rad()
    restore_gripper(env, ids, rows["gripper_goal"].to(env.device), rows["gripper_target"].to(env.device))
    env.episode_length_buf[ids] = 0
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.sim.sense()


class _LayoutPool:
    """A FIFO of ready-to-restore episodes sampled outside the policy step."""

    def __init__(self, env, task, seed, mixed=None, *, capacity=0):
        self.device = torch.device(env.device)
        self.mixed = mixed
        categories = mixed.num_categories if mixed is not None else 1
        self.size = max(_MIN_LAYOUT_BATCH * categories, env.num_envs, capacity)
        self.native_batch = max(_MIN_LAYOUT_BATCH, env.num_envs)
        self.ids = torch.arange(self.size, device=self.device)
        self.generator = torch.Generator(self.device).manual_seed(seed)
        if mixed is not None:
            self.count_generator = np.random.default_rng(self.generator.initial_seed())
            self.bank_generator = torch.Generator(self.device).manual_seed(seed + 1)
        self.task = task
        # Use the actual mjlab setters and joint/mocap addresses. Only the writable
        # pose/velocity buffers are private; geometry and the home controller are read-only.
        scratch = {}
        for key in (*_POSE_FIELDS, "qvel"):
            initial = getattr(env.sim.data, key)[:1]
            scratch[key] = initial.expand(self.size, *initial.shape[1:]).clone()
        self.data = SimpleNamespace(**scratch)
        scene = {}
        for name, entity in env.scene.entities.items():
            sampled = copy(entity)
            sampled._data = replace(entity.data, data=self.data)
            scene[name] = sampled
        self.sampler = SimpleNamespace(scene=scene, device=env.device, sim=env.sim, num_envs=self.size,
                                       action_manager=env.action_manager, extras={})
        robot = scene["robot"]
        robot.write_joint_state_to_sim(robot.data.default_joint_pos[:1].expand(self.size, -1),
                                       robot.data.default_joint_vel[:1].expand(self.size, -1), env_ids=self.ids)
        self.rows = self._sample()
        # Sampling on its own stream lets the native rejection loop wait for its
        # own pending-world counts without blocking the policy's stream or its host thread.
        self.stream = None
        if self.device.type == "cuda":
            self.stream = torch.cuda.Stream(device=self.device)
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
        self.offset = 0
        self.next_batch = None

    def _native(self, count):
        self.task.randomize(self.sampler, self.ids[:count], self.generator)
        result = {key: getattr(self.data, key)[:count] for key in _POSE_FIELDS}
        if "knob" in self.sampler.scene:
            result["knob_start_q"] = self.sampler.scene["knob"].data.joint_pos[:count, 0]
        return result

    def _sample(self):
        event = self.mixed
        if event is None:
            batches = []
            for start in range(0, self.size, self.native_batch):
                native = self._native(min(self.native_batch, self.size - start))
                batches.append({key: value.clone() for key, value in native.items()})
            return {key: torch.cat([batch[key] for batch in batches]) for key in batches[0]}
        # A binomial count followed by uniform positions gives independent live
        # membership. Each remaining episode independently draws a category and row.
        live_count = int(self.count_generator.binomial(self.size, 1 / event.num_categories))
        live = torch.randperm(self.size, device=self.device, generator=self.bank_generator)[:live_count]
        cats = torch.randint(1, event.num_categories, (self.size,), device=self.device, generator=self.bank_generator)
        source = event._bank_indices(cats, None, self.bank_generator)
        result = {key: values.index_select(0, source) for key, values in event.bank.items()}
        if live_count:
            for start in range(0, live_count, self.native_batch):
                dest = live[start:start + self.native_batch]
                for key, value in self._native(len(dest)).items():
                    result[key][dest] = value
            opened = arm_term(self.sampler).cfg.gripper_open
            result["gripper_goal"][live] = opened
            result["gripper_target"][live] = opened
            source[live] = -1
            cats[live] = 0
        result.update(source=source, category=cats)
        return result

    def _produce(self):
        stream = torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()
        with torch.inference_mode(), stream:
            rows = self._sample()
        if self.stream is not None:
            # The last worker can outlive env.close(). Finish reading the scene
            # and private scratch here before releasing these cross-stream tensors.
            self.stream.synchronize()
        return rows

    def prefetch(self):
        if self.next_batch is None:
            self.next_batch = _in_background(self._produce)

    def take(self, count):
        end = self.offset + count
        first = {key: field[self.offset:end] for key, field in self.rows.items()}
        self.offset = min(end, self.size)
        if end <= self.size:
            return first
        self.rows = self.take_prefetched()
        self.offset = end - self.size
        return {key: torch.cat((head, self.rows[key][:self.offset])) for key, head in first.items()}

    def take_prefetched(self):
        self.prefetch()  # Also covers consecutive explicit env.reset calls.
        rows = self.next_batch.result()
        self.next_batch = None
        if self.stream is not None:
            consumer = torch.cuda.current_stream(self.device)
            for value in rows.values():
                value.record_stream(consumer)
        return rows


class _MaskedLayoutPool:
    """Fixed-address FIFO for CUDA graph resets with a device-owned read cursor."""

    def __init__(self, env, task, seed, mixed):
        self.worlds = env.num_envs
        self.source = _LayoutPool(env, task, seed, mixed, capacity=8 * self.worlds)
        self.rows = {key: field.clone() for key, field in self.source.rows.items()}
        self.pages = {0: self.source.rows}
        self.source.rows = None  # Cached pages own the immutable sampler output.
        self.cursor = torch.zeros(1, device=env.device, dtype=torch.long)
        self.start = torch.zeros_like(self.cursor)
        self.slots = self.source.ids
        self.lower = self.upper = 0
        self.window_start_lower = self.window_used_upper = 0
        self.steps = 0
        self.snapshot = None
        if self.cursor.is_cuda:
            self.observer = torch.cuda.Stream(device=self.cursor.device)

    def _read_cursor(self, snapshot, ready):
        # Only the worker waits for this small copy. The policy thread always
        # uses a conservative host-side bound until the sample is available.
        with torch.cuda.stream(self.observer):
            self.observer.wait_event(ready)
            return int(snapshot.cpu().numpy()[0])

    def maintain(self):
        # Poll the cursor asynchronously. If the host has queued many steps,
        # every world could have reset in each of them. Compact before that upper
        # bound can cross the FIFO end; no unconsumed layout is skipped or replayed.
        if not self.cursor.is_cuda:
            self.lower = self.upper = int(self.cursor.numpy()[0])
        elif self.snapshot is not None and self.snapshot.done():
            elapsed = self.steps - self.snapshot_step
            self.lower = self.snapshot.result()
            self.upper = self.lower + elapsed * self.worlds
            self.snapshot = None
        self.window_used_upper = min(self.window_used_upper, self.upper - self.window_start_lower)
        if self.window_used_upper + self.worlds > self.source.size:
            self._refill()
        self.source.prefetch()
        if self.cursor.is_cuda and self.snapshot is None and self.window_used_upper >= self.source.size // 2:
            snapshot = self.cursor.clone()
            ready = torch.cuda.Event()
            ready.record()
            self.snapshot = _in_background(self._read_cursor, snapshot, ready)
            self.snapshot_step = self.steps
        self.steps += 1
        self.upper += self.worlds
        self.window_used_upper += self.worlds

    def _refill(self):
        # Copy an exact window of the seeded, serial page stream. A delayed
        # cursor observation can request a page early, never discard its tail.
        size = self.source.size
        first = self.lower // size
        last = (self.upper + size - 1) // size
        for page in range(max(self.pages) + 1, last + 1):
            self.pages[page] = self.source.take_prefetched()
        for page in tuple(self.pages):
            if page < first:
                del self.pages[page]
        index = self.cursor + self.slots - first * size
        for key, field in self.rows.items():
            values = torch.cat([self.pages[page][key] for page in range(first, last + 1)])
            torch.index_select(values, 0, index, out=field)
        self.start.copy_(self.cursor)
        self.window_start_lower = self.lower
        self.window_used_upper = 0

    def read(self, mask):
        count = mask.cumsum(0)
        # False lanes perform an in-range gather as well; callers mask the writes.
        index = (self.cursor - self.start + count - 1).clamp_min(0)
        self.cursor.add_(count[-1])
        return {key: field.index_select(0, index) for key, field in self.rows.items()}


def prepare_layout_pool(env, env_ids):
    """Warm the layout FIFO once the action manager exists and startup dynamics are installed."""
    cfg = env.event_manager.get_term_cfg("reset_from_bank")
    category = cfg.params.get("category")
    if EPISODE_SEEDS not in env.extras and not (isinstance(category, int) and category > 0):
        cfg.func.prepare_pool(cfg.params["task"], cfg.params["seed"])


def maintain_layout_pool(env, env_ids):
    """Queue a full native batch while policy steps consume the current layout pool."""
    event = env.event_manager.get_term_cfg("reset_from_bank").func
    if event.pool is not None and EPISODE_SEEDS not in env.extras:
        event.pool.prefetch()


class ResetFromBank:
    """Restore poses before the controller reset, then restore gripper state after it."""

    def __init__(self, cfg, env):
        self.env = env
        self.pool = None
        task = cfg.params["task"]
        path = cfg.params.get("bank_path")
        self.num_categories = 1
        if path is not None:
            bank = torch.load(path, weights_only=True, map_location=env.device)
            meta = bank["meta"]
            actual = (bank["task"], meta["controller"], meta["physics_dt"], meta["policy_dt"])
            expected = (task.name, "imp", env.physics_dt, env.step_dt)
            if actual != expected:
                raise ValueError(f"Reset bank {path}: expected task/controller/dt {expected}, got {actual}")
            groups = [bank["states"][name] for name in bank["categories"]]
            self.num_categories += len(groups)
            sizes = [len(group["qpos"]) for group in groups]
            self.sizes = torch.tensor(sizes, device=env.device)
            self.starts = self.sizes.cumsum(0) - self.sizes
            columns = (*_POSE_FIELDS, "gripper_goal", "gripper_target")
            if "knob_start_q" in groups[0]:
                columns += ("knob_start_q",)
            self.bank = {key: torch.cat([group[key] for group in groups]) for key in columns}
        self.category = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.source_row = torch.full_like(self.category, -1)
        env.extras["reset_category"] = self.category
        self.goal = torch.zeros((env.num_envs, 1), device=env.device)
        self.target = torch.zeros_like(self.goal)
        episode_seeds = cfg.params.get("episode_seeds")
        if episode_seeds is not None:
            seeds = list(episode_seeds)
            padded = seeds + seeds[-1:] * (env.num_envs - len(seeds))
            env.extras[EPISODE_SEEDS] = torch.as_tensor(padded, device=env.device)

    def prepare_pool(self, task, seed):
        self.pool = _LayoutPool(self.env, task, seed)

    @property
    def uses_training_distribution(self):
        reset = self.env.event_manager.get_term_cfg("reset_from_bank")
        return reset.params.get("category") is None and EPISODE_SEEDS not in self.env.extras

    def prepare_masked_pool(self, task, seed):
        """Allocate the fixed-address graph FIFO before the first masked training step."""
        mixed = self if self.num_categories > 1 else None
        # Explicit env.reset() draws from its own FIFO; reserve a separate random
        # stream so the first autoresets cannot replay that initial batch.
        self.masked_pool = _MaskedLayoutPool(self.env, task, seed ^ 0x504F4F4C, mixed)
        if "knob" in self.env.scene.entities and "knob_start_q" not in self.env.extras:
            capture_episode_context(self.env)

    def maintain_masked_pool(self):
        """Schedule native rejection sampling and queue refills outside graph replay."""
        self.masked_pool.maintain()

    def reset_masked(self, env, mask):
        """Restore exactly the finishing worlds. All buffers and kernel sizes are fixed."""
        rows = self.masked_pool.read(mask)
        data = env.sim.data
        for key in _POSE_FIELDS:
            field = getattr(data, key)[:]
            keep = mask.view(-1, *([1] * (field.ndim - 1)))
            torch.where(keep, rows[key], field, out=field)
        data.qvel[:].masked_fill_(mask[:, None], 0)
        if "knob_start_q" in rows:
            knob = env.extras["knob_start_q"]
            torch.where(mask, rows["knob_start_q"], knob, out=knob)
        if self.num_categories > 1:
            for field, key in ((self.goal, "gripper_goal"), (self.target, "gripper_target"),
                               (self.category, "category"), (self.source_row, "source")):
                keep = mask.view(-1, *([1] * (field.ndim - 1)))
                torch.where(keep, rows[key], field, out=field)

    def _live(self, task, seed, ids, episode_seeds):
        if episode_seeds is not None:
            _reset(self.env, ids, task, seed)
            if "knob" in self.env.scene.entities:
                if "knob_start_q" not in self.env.extras:
                    capture_episode_context(self.env)
                self.env.extras["knob_start_q"][ids] = self.env.scene["knob"].data.joint_pos[ids, 0]
        else:
            if self.pool is None:
                self.prepare_pool(task, seed)
            _write_poses(self.env, ids, self.pool.take(len(ids)))

    def _bank_indices(self, cats, seeds, generator=None):
        groups = (cats - 1).clamp_min(0)
        sizes = self.sizes[groups]
        if seeds is None:
            local = (torch.rand(len(cats), device=cats.device, generator=generator) * sizes).long()
        else:
            local = seeds % sizes
        return self.starts[groups] + local

    def __call__(self, env, env_ids, *, task, bank_path=None, category=None, seed=0, episode_seeds=None):
        """Training draws independent uniform categories; an explicit evaluation seed selects a native layout or row."""
        self._select(env, env_ids, task, category, seed)
        arm_term(env)._bank_reset_source = self

    def _select(self, env, ids, task, category, seed):
        seeds = env.extras.get(EPISODE_SEEDS)
        self.source_row[ids] = -1
        if category is None:
            # Sampling the binomial count and uniformly permuting world IDs gives
            # iid uniform categories without a device-to-host read for the number of live rows.
            n_live = int(np.random.binomial(len(ids), 1 / self.num_categories))
            order = ids[torch.randperm(len(ids), device=env.device)] if self.num_categories > 1 else ids
            live, dest = order[:n_live], order[n_live:]
            self.category[live] = 0
            if n_live:
                self._live(task, seed, live, seeds)
            if len(dest):
                cats = torch.randint(1, self.num_categories, (len(dest),), device=env.device)
                self.category[dest] = cats
                self._write_bank(dest, self._bank_rows(dest, cats, None))
            return

        if isinstance(category, int):
            if not 0 <= category < self.num_categories:
                raise ValueError(f"Reset categories for {task.name} must lie in 0..{self.num_categories - 1}")
            self.category[ids] = category
            if category == 0:
                self._live(task, seed, ids, seeds)
            else:
                self._write_bank(ids, self._bank_rows(ids, self.category[ids], None if seeds is None else seeds[ids]))
            return

        fixed = torch.as_tensor(category).to(env.device, non_blocking=True).expand(env.num_envs)
        torch._assert_async(((fixed >= 0) & (fixed < self.num_categories)).all(),
                            f"Reset categories for {task.name} must lie in 0..{self.num_categories - 1}")
        cats = fixed[ids]
        self.category[ids] = cats
        if seeds is not None:
            # Native per-episode replay owns its seed-to-layout mapping, including
            # rejection sampling. Only live evaluation worlds need that replay.
            live = ids[cats == 0]
            if len(live):
                self._live(task, seed, live, seeds)
        else:
            self._live(task, seed, ids, None)
        if self.num_categories > 1:
            rows = self._bank_rows(ids, cats, None if seeds is None else seeds[ids])
            for key in _POSE_FIELDS:
                before = getattr(env.sim.data, key)[ids]
                mask = (cats != 0).reshape(-1, *([1] * (before.ndim - 1)))
                rows[key] = torch.where(mask, rows[key], before)
            if "knob_start_q" in rows:
                if "knob_start_q" not in env.extras:
                    capture_episode_context(env)
                rows["knob_start_q"] = torch.where(cats != 0, rows["knob_start_q"], env.extras["knob_start_q"][ids])
            self._write_bank(ids, rows)

    def _bank_rows(self, ids, cats, seeds):
        index = self._bank_indices(cats, seeds)
        self.source_row[ids] = torch.where(cats == 0, -1, index)
        return {key: values.index_select(0, index) for key, values in self.bank.items()}

    def _write_bank(self, ids, rows):
        _write_poses(self.env, ids, rows)
        self.goal[ids] = rows["gripper_goal"]
        self.target[ids] = rows["gripper_target"]

    def reset(self, env_ids):
        """mjlab calls this after ActionManager.reset initializes controller state and clears history."""
        if self.num_categories > 1:
            bank = self.category[env_ids] != 0
            opened = arm_term(self.env).cfg.gripper_open
            goal = torch.where(bank[:, None], self.goal[env_ids], opened)
            target = torch.where(bank[:, None], self.target[env_ids], opened)
            restore_gripper(self.env, env_ids, goal, target, bank=bank)
