"""Connect native Drawer resets, replay and policy observations on the KUKA cell.

Call configure_drawer(cfg) before constructing the environment and DrawerAdapter(env)
for SuperMimic. Bank rows store capture_process(env, ids) as drawer_process, beside
qpos. The stage references are measured in iiwa_link_0 (metres), counters in 50 ms
steps. Only the native success termination advances real milestones.
"""

from dataclasses import replace

import torch
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.utils.noise.noise_cfg import UniformNoiseCfg

from clab.control.actions import arm_term
from clab.env.make import success_steps
from clab.env.task import robot_touches
from clab.rl import terms
from clab.rl.adapter import KukaAdapter, capture_state
from clab.rl.reset_categories import Category
from clab.rl.reset_validation import DRIFT_LIMIT, HoldContacts
from clab.rl.resets import ResetFromBank
from clab.rl.tasks.drawer import TASK_BINDING
from clab.rl.tasks.drawer.geometry import PROCESS_FIELDS, PROCESS_OBS_DIM
from clab.rl.tasks.drawer.mdp import advance_process
from clab.tasks.drawer import task as native

# End-of-phase boundaries. Order preserves the original Drawer curriculum.
RESET_CATEGORIES = {
    "grasped_on_table": Category("close", "grasped_on_table"),
    "grasped_in_air": Category("pick_lift", "grasped_in_air"),
    "held_above_open_drawer": Category("place_hover", "held_over_opening"),
    "released_in_open_drawer": Category("place_retreat", "released_inside"),
    "partly_closed": Category("push", "partly_closed", hinge_midpoint=True),
    "approach": Category("pick_approach", "approach", alternate_midpoint="pick_descend"),
    "pre_grasp": Category("pick_descend", "pregrasp"),
    # T3 to the release snapshot spans 17–21 steps on the held-out descents.
    "lowering_into_open_drawer": Category("place_lower", "held_over_opening", midpoint=True),
    # Two opening commands bring release within the horizon while keeping the
    # ten-step validation hold clear of the pod's impact with the drawer floor.
    "releasing_in_open_drawer": Category("place_lower", "releasing_inside", after_steps=2),
    # The first bilateral sample precedes confirmation by five ticks. Start
    # before contact so the policy must finish closing without that witness.
    "closing_on_table": Category("pick_descend", "closing_on_table", after_steps=10),
}
HALF_CLOSED_SLIDE = 0.07  # First crossing in push, in metres along housing x.
CONTACT_CAPACITY = (64, 224)
VALIDATION_NOTES = {
    "approach": "Open hand approaching a stationary object without robot contact.",
    "live": "Native random layout, stage 0, measured pod_z0 and all other witnesses zero.",
    "pre_grasp": "Stage 0, open pads straddle the resting pod before close.",
    "closing_on_table": "Ten close commands in, then confirm bilateral contact during the hold.",
    "grasped_on_table": "Stage 0, preserve the stable two-finger count, confirmation and pod_z0.",
    "grasped_in_air": "Stage 1, lift witnessed, bilateral grasp maintained above the table.",
    "held_above_open_drawer": "Stage 1, bilateral grasp maintained over the drawer footprint.",
    "lowering_into_open_drawer": "Stage 1, halfway down with bilateral contact over the open tray.",
    "releasing_in_open_drawer": "Stage 1, opening around the seated pod in the open tray.",
    "released_in_open_drawer": "Stage 2, pod inside and released; preserve measured close_q and pushed.",
    "partly_closed": "Stage 2, push contact witnessed and slide crossed 0.07 m; preserve close_q and pushed.",
}


def midpoint_trigger(env):
    """The collector takes the first crossing during the expert's push phase."""
    return lambda: env.scene["drawer"].data.joint_pos[:, 0] <= HALF_CLOSED_SLIDE


def capture_process(env, ids):
    proc = native.process(env)
    return torch.stack([getattr(proc, key)[ids] for key in PROCESS_FIELDS], -1)


def restore_process(env, ids, rows):
    """Restore actual witnesses, including the slide measured at the release transition."""
    proc = native.process(env)
    for key, column in zip(PROCESS_FIELDS, rows.unbind(-1), strict=True):
        target = getattr(proc, key)
        target[ids] = column.to(target)


class DrawerHoldContacts(HoldContacts):
    """Include tray and housing penetrations during all ten steps of the validation hold."""

    def __init__(self, env, obj):
        super().__init__(env, obj)
        self.drawer = HoldContacts(env, "drawer")

    def observe(self):
        self.drawer.minimum.zero_()
        return torch.minimum(super().observe(), self.drawer.observe(), out=self.minimum)


def category_ok(env, category, contacts, start):
    """Validate the inherited native witnesses and the current physical category."""
    proc = native.process(env)
    pod = env.scene["pod"].data.root_link_pos_w
    if category.condition == "approach":
        return (
            (proc.stage == 0)
            & ~proc.failed
            & ((pod - start).norm(dim=-1) < DRIFT_LIMIT)
            & (arm_term(env)._gripper_goal[:, 0] == 0)
            & ~robot_touches(env, "pod")
        )
    local, slide = native._pod_in_housing(env)
    over = ((local[:, 0] - slide).abs() < 0.08) & (local[:, 1].abs() < 0.08)
    inside = over & (local[:, 2] < 0.06)
    opened = slide > HALF_CLOSED_SLIDE
    checking = category.condition
    if checking in ("released_inside", "partly_closed"):
        released = (proc.stage == 2) & ~proc.failed & inside & ~robot_touches(env, "pod")
        if checking == "partly_closed":
            return released & proc.pushed & ((slide - HALF_CLOSED_SLIDE).abs() <= DRIFT_LIMIT)
        return released & opened

    pads = env.sim.data.geom_xpos[:, contacts.pad_ids].reshape(-1, 2, 2, 3).mean(2)
    span = pads[:, 1] - pads[:, 0]
    along = ((pod - pads[:, 0]) * span).sum(-1)
    between = (along >= 0) & (along <= span.square().sum(-1))
    if checking == "pregrasp":
        arm = arm_term(env)
        return (
            (proc.stage == 0)
            & ~proc.failed
            & ~proc.confirmed
            & opened
            & between
            & ((pod - start).norm(dim=-1) < DRIFT_LIMIT)
            & (arm._gripper_goal[:, 0] == arm.cfg.gripper_open)
            & (
                (arm.tcp_pose()[0] - pod - pod.new_tensor((0, 0, native.GRASP_Z))).norm(dim=-1)
                < 0.03
            )
        )
    if checking == "closing_on_table":
        arm = arm_term(env)
        target = arm._gripper_target[:, 0]
        partial = (target > arm.cfg.gripper_open) & (target < arm.cfg.gripper_closed)
        # A restored hold starts at tick zero. The pod must stay on the
        # table while the saved target keeps advancing toward full closure.
        tick = env.episode_length_buf
        return (
            (proc.stage == 0)
            & ~proc.failed
            & opened
            & between
            & ((pod - start).norm(dim=-1) < DRIFT_LIMIT)
            & ((pod[:, 2] - proc.pod_z0).abs() < DRIFT_LIMIT)
            & (arm._gripper_goal[:, 0] == arm.cfg.gripper_closed)
            & ((tick > 0) | (partial & ~proc.confirmed & (proc.grasp_count == 0)))
            & ((tick < success_steps()) | (proc.confirmed & (contacts.touches == 3)))
        )
    grasped = between & (contacts.touches == 3) & proc.confirmed & ~proc.failed & opened
    if checking == "grasped_on_table":
        return grasped & (proc.stage == 0) & ((pod[:, 2] - proc.pod_z0).abs() < DRIFT_LIMIT)
    held = grasped & (proc.stage == 1) & (pod[:, 2] >= start[:, 2] - DRIFT_LIMIT)
    if checking == "held_over_opening":
        return held & over
    if checking == "releasing_inside":
        # The hold continues opening. After bilateral contact ends, require
        # the native release witness instead of insisting on both pads.
        arm = arm_term(env)
        return (
            (proc.stage == 1)
            & proc.confirmed
            & ~proc.failed
            & opened
            & inside
            & between
            & (arm._gripper_goal[:, 0] == arm.cfg.gripper_open)
            & ((contacts.touches == 3) | (proc.release_count > 0))
        )
    return held & (pod[:, 2] - proc.pod_z0 >= native.MIN_POD_LIFT)


class _FixedProcess(native.Process):
    """Keep process tensors at fixed addresses when the native endpoint is graph-replayed."""

    def update(self, **measurements):
        fields = {key: getattr(self, key) for key in PROCESS_FIELDS}
        updated = advance_process(fields, **measurements)
        for key, value in updated.items():
            fields[key].copy_(value)
        return (self.stage == 3) & ~self.failed


def _randomize_pool(scratch, ids, generator):
    # The shared sampler exposes scene buffers but omits the size native Process needs.
    scratch.num_envs = scratch.scene["pod"].data.data.qpos.shape[0]
    native.randomize(scratch, ids, generator)


class DrawerResetFromBank(ResetFromBank):
    """Restore process witnesses along with poses, including selective and masked resets."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.pod_z = int(env.scene["pod"].indexing.free_joint_q_adr[2])
        self.process_rows = None
        path = cfg.params.get("bank_path")
        if path is not None:
            # The shared event retains physical columns only. mmap reads just this
            # task column and keeps source_row aligned even for subset/reordered banks.
            bank = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            self.process_rows = torch.cat(
                [bank["states"][name]["drawer_process"] for name in bank["categories"]]
            ).to(env.device)

    def prepare_pool(self, task, seed):
        super().prepare_pool(replace(task, randomize=_randomize_pool), seed)

    def prepare_masked_pool(self, task, seed):
        env = self.env
        ids = torch.arange(env.num_envs, device=env.device)
        current = capture_process(env, ids)
        env.extras["drawer_process"] = _FixedProcess(env.num_envs, env.device)
        restore_process(env, ids, current)
        super().prepare_masked_pool(replace(task, randomize=_randomize_pool), seed)

    def _process_rows(self, env, ids):
        z = env.sim.data.qpos[:, self.pod_z][ids]
        live = z.new_zeros((len(z), len(PROCESS_FIELDS)))
        live[:, PROCESS_FIELDS.index("pod_z0")] = z
        if self.process_rows is None:
            return live
        source = self.source_row[ids]
        return torch.where((source >= 0)[:, None], self.process_rows[source.clamp_min(0)], live)

    def _select(self, env, ids, task, category, seed):
        super()._select(env, ids, task, category, seed)
        restore_process(env, ids, self._process_rows(env, ids))

    def reset_masked(self, env, mask):
        super().reset_masked(env, mask)
        rows = self._process_rows(env, slice(None))
        proc = native.process(env)
        for key, column in zip(PROCESS_FIELDS, rows.unbind(-1), strict=True):
            target = getattr(proc, key)
            torch.where(mask, column.to(target), target, out=target)


def _physical_frame(env):
    return terms._measurements(env, "drawer").physical_frame(env)


def _process_frame(env):
    return terms._measurements(env, "drawer").process_observation(env)


def _critic_observation(env, task_name):
    if not hasattr(env, "termination_manager"):
        return terms.critic_observation(env, task_name)
    state, context = capture_state(env)
    history = env.observation_manager._group_obs_term_history_buffer["actor"]["frame"].buffer
    actor = torch.cat((history.flatten(1), _process_frame(env)), -1)
    return env._kuka_mdp_capture.mdp.critic_features(state, context, actor)


def configure_drawer(cfg):
    """Keep five physical frames but only the *current* process for actor and critic."""
    cfg.events["reset_from_bank"].func = DrawerResetFromBank
    actor = cfg.observations["actor"]
    frame = actor.terms["frame"]
    amplitude = TASK_BINDING.measurements.noise[:-PROCESS_OBS_DIM]
    actor.terms["frame"] = replace(
        frame,
        func=_physical_frame,
        params={},
        noise=UniformNoiseCfg(n_min=tuple(-x for x in amplitude), n_max=amplitude),
    )
    actor.terms["process"] = ObservationTermCfg(func=_process_frame)
    cfg.observations["critic"].terms["features"].func = _critic_observation
    return cfg


class DrawerAdapter(KukaAdapter):
    """Keep exact replay state independent of the shorter, stage-masked critic observation."""

    def read(self, observations=None):
        return capture_state(self.env)

    def observation_errors(self, state, context, observations):
        predicted = self.mdp.observe(state, context)
        latest = observations[..., -self.mdp.frame_dim :]
        actor = self.env.cfg.observations.get("actor")
        if actor is None or not actor.enable_corruption:
            scale = latest.abs().clamp_min(1.0)
            return ((predicted - latest).abs() / scale).amax(), latest.new_zeros(())
        clean = terms._measurements(self.env, "drawer").observation(self.env)
        residual = latest - clean
        noise = actor.terms["frame"].noise
        lower = latest.new_tensor((*noise.n_min, *(0.0,) * PROCESS_OBS_DIM))
        upper = latest.new_tensor((*noise.n_max, *(0.0,) * PROCESS_OBS_DIM))
        excess = torch.maximum(lower - residual, residual - upper).amax().clamp_min(0)
        scale = clean.abs().clamp_min(1.0)
        return ((predicted - clean).abs() / scale).amax(), excess
