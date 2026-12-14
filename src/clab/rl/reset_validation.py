"""Validate restored expert states with ten zero-relative impedance commands.

For example, validate(env, rows, "grasped_in_air") returns a Boolean per row.
Expert collection uses absolute commands. The validator selects relative input
for the hold and then restores the expert input mode. It samples object contacts
every 1 ms and category conditions at 20 Hz. Each completed drawer step advances
the native process witnesses. Positions use metres in iiwa_link_0 and rotations use wxyz.
"""

import math

import torch
import warp as wp
from mjlab.managers.metrics_manager import MetricsManager, MetricsTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from clab.control.actions import ImpedanceStop, arm_term
from clab.env.task import robot_touches
from clab.expert import planar_yaw
from clab.rl.reset_categories import DOOR_MID_ANGLE, Category, categories_for
from clab.rl.resets import restore
from clab.tasks.banana.task import GRASP_POINT
from clab.tasks.box_in_bin.task import GRASP_HEIGHT
from clab.tasks.color_sort import task as sort
from clab.tasks.cup_stack import task as cups
from clab.tasks.door_open import task as door
from clab.tasks.gear_mesh.task import GRASP_Z as GEAR_GRASP_Z
from clab.tasks.knob_turn import task as knob
from clab.tasks.mug_hang.task import GRASP as MUG_GRASP
from clab.tasks.shape_sorter import task as shape
from clab.tasks.shelf_place import task as shelf
from clab.tasks.square.task import HANDLE_X
from clab.tasks.sweep import task as sweep
from clab.tasks.tee_place import task as tee

PENETRATION_LIMIT = 0.002
DRIFT_LIMIT = 0.005
HINGE_DRIFT = math.radians(2.0)
MID_ANGLE_TOLERANCE = math.radians(5.0)


@wp.kernel
def _contact_extrema(
    count: wp.array[int],
    pair: wp.array[wp.vec2i],
    world: wp.array[int],
    dist: wp.array[float],
    kind: wp.array[int],
    minimum: wp.array[float],
    touches: wp.array[int],
):
    i = wp.tid()
    if i >= count[0]:
        return
    g = pair[i]
    a = kind[g[0]]
    b = kind[g[1]]
    # 4 is the graspable part, 8 the rest of the moving object; 1/2 are pads.
    if (a >= 16 or b >= 16) and (a != b or a == 16):
        # Extra objects: hook/cube/arch pairs, and sweep cubes against anything.
        wp.atomic_min(minimum, world[i], dist[i])
    elif (a >= 4) != (b >= 4):
        wp.atomic_min(minimum, world[i], dist[i])
        if dist[i] <= 0.0 and (a == 4 or b == 4):
            bit = 4 if a == 3 or b == 3 else (a | b) & 3
            wp.atomic_or(touches, world[i], bit)


class HoldContacts:
    """Worst object contact distance since restore; bilateral fingertip touches at a sample."""

    def __init__(self, env, obj):
        self.env = env
        model = env.sim.mj_model
        self.pad_ids = [
            model.geom(f"robot/gripper_{side}_pad{part}").id
            for side in ("left", "right")
            for part in (1, 2)
        ]
        kind = torch.zeros(model.ngeom, dtype=torch.int32, device=env.device)
        if obj in ("cabinet", "knob"):
            moving_body = "door" if obj == "cabinet" else "knob"
            body = model.body(f"{obj}/{moving_body}").id
            geom_ids = (model.geom_bodyid == body).nonzero()[0].tolist()
            kind[geom_ids] = 8
            # The door assembly includes a panel and two horizontal brackets.
            # Only the vertical pull bar is pinched by the expert.
            part = "handle" if obj == "cabinet" else "knob"
            kind[model.geom(f"{obj}/{part}_collision_0").id] = 4
        elif obj == "broom":
            # No native robot_broom sensor. Record other robot contacts separately
            # from pad contacts, and count only handle pinches as a grasp.
            kind[env.scene["robot"].indexing.geom_ids.long()] = 3
            kind[env.scene[obj].indexing.geom_ids.long()] = 8
            kind[model.geom("broom/broom_collision_2").id] = 4
            for name in sweep.CUBES:
                kind[env.scene[name].indexing.geom_ids.long()] = 16
        else:
            kind[env.scene[obj].indexing.geom_ids.long()] = 4
        if obj in ("cube_red", "circle"):
            if obj == "circle":
                blocks, fixtures = shape.SHAPES, ("base",)
            else:
                blocks, fixtures = sort.TASK.objects, tuple(f"tray_{c}" for c in sort.COLORS)
            self.other_blocks = [HoldContacts(env, name) for name in blocks[1:]]
            for i, name in enumerate((*blocks[1:], *fixtures), 1):
                kind[env.scene[name].indexing.geom_ids.long()] = 16 * i
        if obj == "hook":
            # Distinct labels include hook/cube, hook/arch and cube/arch penetrations.
            kind[env.scene["cube"].indexing.geom_ids.long()] = 16
            kind[env.scene["arch"].indexing.geom_ids.long()] = 32
        if obj in cups.CUPS:
            for name in cups.CUPS:
                if name != obj:
                    kind[env.scene[name].indexing.geom_ids.long()] = 16
        kind[self.pad_ids[:2]], kind[self.pad_ids[2:]] = 1, 2
        self.minimum = torch.zeros(env.num_envs, device=env.device)
        self.touches = torch.zeros_like(self.minimum, dtype=torch.int32)
        d = env.sim.wp_data
        self.inputs = [
            d.nacon,
            d.contact.geom,
            d.contact.worldid,
            d.contact.dist,
            wp.from_torch(kind),
            wp.from_torch(self.minimum),
            wp.from_torch(self.touches),
        ]

    def observe(self):
        d = self.env.sim.wp_data
        wp.launch(
            _contact_extrema, dim=d.naconmax, inputs=self.inputs, device=self.env.sim.wp_device
        )
        return self.minimum


def _between_pads(env, obj, pad_ids):
    pads = env.sim.data.geom_xpos[:, pad_ids].reshape(-1, 2, 2, 3).mean(dim=2)
    entity = env.scene[obj].data
    if obj == "cabinet" or obj == "knob":
        moving_body = "door" if obj == "cabinet" else "knob"
        body = env.sim.mj_model.body(f"{obj}/{moving_body}").id
        position, quat = env.sim.data.xpos[:, body], env.sim.data.xquat[:, body]
        anchor = (
            (*door.BAR, door.GRASP_Z)
            if obj == "cabinet"
            else (0, 0, knob.KNOB_HEIGHT - knob.GRASP_DEPTH)
        )
        local = position.new_tensor(anchor).expand_as(position)
    else:
        position, quat = entity.root_link_pos_w, entity.root_link_quat_w
        if obj in sort.TASK.objects:
            local = position.new_tensor((0, 0, sort.GRASP_HEIGHT)).expand_as(position)
        elif obj in shape.SHAPES:
            anchor = (*shape.PARTS[obj]["grasp_xy"], shape.HALF_HEIGHT - shape.GRASP_BELOW_TOP)
            local = position.new_tensor(anchor).expand_as(position)
        elif obj == "bowl":
            # Pick grasps the near-vertical rim. Carry can tilt the bowl, so look
            # up the material point in the bowl frame at the current jaw azimuth.
            jaw = quat_apply_inverse(quat, pads.mean(dim=1) - position)
            radial = torch.nn.functional.normalize(jaw[:, :2], dim=-1)
            local = torch.cat(
                (
                    radial * (shelf.RIM_R - shelf.WALL / 2),
                    torch.full_like(jaw[:, 2:3], shelf.BOWL_H - shelf.GRASP_DEPTH),
                ),
                dim=-1,
            )
        else:
            anchor = {
                "box": (0, 0, GRASP_HEIGHT),
                "banana": GRASP_POINT,
                "broom": (0, 0, sweep.HANDLE_TOP - sweep.GRASP_BELOW_TOP),
                "gear": (0, 0, GEAR_GRASP_Z),
                "nut": (HANDLE_X, 0, 0),
                "hook": (0, 0, 0.0125),
                "tee": (0, tee.GRASP_Y, tee.GRASP_HEIGHT),
                "mug": MUG_GRASP,
            }[obj]
            local = position.new_tensor(anchor).expand_as(position)
    point = position + quat_apply(quat, local)
    span = pads[:, 1] - pads[:, 0]
    along = ((point - pads[:, 0]) * span).sum(-1)
    return (along >= 0) & (along <= span.square().sum(-1))


def _wrap(angle):
    return torch.atan2(angle.sin(), angle.cos())


def _hinge_ok(env, obj, category, initial):
    initial_q, initial_tcp_yaw = initial
    angle = env.scene[obj].data.joint_pos[:, 0]
    delta = _wrap(angle - initial_q)
    stable = delta.abs() <= HINGE_DRIFT
    # top_down(0) points TCP x along world -x. The knob turns about +z
    # and the door opens about -z; subtract the actual signed hinge motion.
    yaw = planar_yaw(arm_term(env).tcp_pose()[1]) - math.pi
    if category.condition == "grasped":
        sign = -1 if obj == "cabinet" else 1
        stable &= _wrap(yaw - initial_tcp_yaw - sign * delta).abs() <= HINGE_DRIFT
    if obj == "cabinet":
        if category.phase == "swing":
            target = DOOR_MID_ANGLE if category.hinge_midpoint else door.EXPERT_ANGLE
            return stable & ((angle - target).abs() <= MID_ANGLE_TOLERANCE)
        return stable & (angle.abs() <= HINGE_DRIFT)

    start_q = env.extras["knob_start_q"]
    error = knob.error(env)
    required = _wrap(error + angle - start_q)
    if category.phase == "turn":
        if category.hinge_midpoint:
            return stable & (_wrap(angle - start_q - required / 2).abs() <= MID_ANGLE_TOLERANCE)
        return stable & (error.abs() <= knob.TOLERANCE)
    stable &= _wrap(angle - start_q).abs() <= HINGE_DRIFT
    if category.condition == "pregrasp":
        stable &= _wrap(yaw + required / 2).abs() <= MID_ANGLE_TOLERANCE
    return stable


def _sort_positions(env, blocks):
    return torch.stack([env.scene[name].data.root_link_pos_w for name in blocks], 1)


def _pinched(env, blocks, contacts):
    # Resolve pad contacts per block so a split pinch cannot pass.
    for extra in contacts.other_blocks:
        extra.touches.zero_()
        extra.observe()
    both = torch.stack([m.touches == 3 for m in (contacts, *contacts.other_blocks)], 1)
    between = torch.stack([_between_pads(env, name, contacts.pad_ids) for name in blocks], 1)
    return both & between


def _shape_rotations(env):
    return torch.stack([env.scene[name].data.root_link_quat_w for name in shape.SHAPES], 1)


def _shape_start(env, category):
    # A round's block counts only after release, never during insertion.
    phase, k, *_ = category.phase.split("_")
    completed = int(k) + int(phase == "retreat")
    inserted = shape.inserted(env)
    count_ok = inserted.sum(1) == completed
    return _sort_positions(env, shape.SHAPES), _shape_rotations(env), inserted, count_ok


def _shape_ok(env, category, contacts, start):
    initial, rotations, inserted, count_ok = start
    positions = _sort_positions(env, shape.SHAPES)
    # A seated cylinder can briefly spin above the native speed limit.
    # Check native insertion on restore, then bound actual pose drift throughout.
    stable = count_ok & ((positions - initial).norm(dim=-1) < DRIFT_LIMIT).all(1)
    cosine = (_shape_rotations(env) * rotations).sum(-1).abs()
    stable &= (cosine >= math.cos(HINGE_DRIFT / 2)).all(1)
    holes, _ = shape._holes(env)
    offset = positions - holes
    bottom = offset[:, :, 2] - shape.HALF_HEIGHT
    lateral = offset[:, :, :2].norm(dim=-1)
    depth = bottom - (shape.HOLE_FLOOR - shape.BASE_TOP)
    inside = (lateral < shape.CLEARANCE + 0.002) & (depth > -0.001) & (depth <= shape.DEPTH_TOL)
    touching = torch.stack([robot_touches(env, name) for name in shape.SHAPES], 1)
    supported = torch.stack(
        [env.scene[f"{name}_support"].data.found.flatten(1).any(1) for name in shape.SHAPES], 1
    )
    stable &= ((inside & supported & ~touching) == inserted).all(1)
    if category.condition in ("grasped", "lowering"):
        # A held block cannot satisfy native inserted(), which requires release.
        if category.condition == "lowering":
            near = (
                (lateral < shape.CLEARANCE + 0.002)
                & (depth > -0.001)
                & (bottom < shape.HOVER + DRIFT_LIMIT)
            )
        elif category.phase == "insert_3":
            near = inside
        else:
            # The expert ends carry within 8 mm, before the precision alignment.
            near = torch.hypot(lateral, bottom - shape.CARRY) < 0.008 + DRIFT_LIMIT
        return stable & (near & touching & _pinched(env, shape.SHAPES, contacts)).any(1)
    arm = arm_term(env)
    empty = (arm._gripper_goal[:, 0] == 0) & ~touching.any(1) & ~robot_touches(env, "base")
    if category.condition in ("pregrasp", "pickup"):
        between = torch.stack([_between_pads(env, name, contacts.pad_ids) for name in shape.SHAPES], 1)
        if category.condition == "pickup":
            # A distant block can project between the jaws after retreat.
            # Allow the 15 mm approach jitter, 8 mm tolerance and triangle offset.
            tcp = arm.tcp_pose()[0]
            near = (positions[..., :2] - tcp[:, None, :2]).norm(dim=-1) < 0.030
            between &= near & ~inserted
        empty &= between.any(1)
    if category.condition == "pickup":
        # Only the first pickup mixes two loaded starts (table and carry).
        # Later pickups mix the table pinch with the open descent.
        pinched = _pinched(env, shape.SHAPES, contacts) & touching
        closed = arm._gripper_goal[:, 0] == arm.cfg.gripper_closed
        if category.phase == "pick_0_descend":
            return stable & closed & pinched.any(1)
        on_table = (bottom + shape.BASE_TOP).abs() < DRIFT_LIMIT
        return stable & (empty | (closed & (pinched & on_table).any(1)))
    return stable & empty


def _sort_ok(env, category, contacts, start):
    positions = _sort_positions(env, sort.TASK.objects)
    drift = (positions - start).norm(dim=-1)
    stable = (drift < DRIFT_LIMIT).all(1)
    sorted_now = torch.stack([sort.sorted_cube(env, c) for c in sort.COLORS], 1)
    # Expert phase names encode the zero-based round. Only after retreat
    # has the current cube joined the previous rounds' released cubes.
    _, index, phase = category.phase.split("_")
    completed = int(index) + (phase == "retreat")
    touching = torch.stack([robot_touches(env, name) for name in sort.TASK.objects], 1)
    if category.condition == "pregrasp" and completed:
        # At later picks a seated cube can briefly exceed the native speed
        # limit on restore. Require native rest initially and throughout
        # the second half of the hold (ticks 6–10). Always keep the
        # same cubes seated, supported and free of the hand at every tick.
        from clab.env.make import success_steps

        tick = env.episode_length_buf
        require_rest = (tick == 0) | (tick > success_steps() // 2)
        trays = [env.scene[f"tray_{c}"].data for c in sort.COLORS]
        centres = torch.stack([tray.root_link_pos_w for tray in trays], 1)
        rotations = torch.stack([tray.root_link_quat_w for tray in trays], 1)

        def seated(points):
            local = quat_apply_inverse(rotations, points - centres)
            inside = (local[..., :2].abs() < sort.INNER_HALF).all(-1)
            return inside & ((local[..., 2] - sort.TRAY_FLOOR - sort.CUBE_HALF).abs() < 0.01)

        initial = seated(start)
        support = torch.stack(
            [env.scene[f"{c}_support"].data.found.flatten(1).any(1) for c in sort.COLORS], 1
        )
        stable &= initial.sum(1) == completed
        stable &= ((seated(positions) & support) == initial).all(1)
        stable &= ~require_rest | (sorted_now == initial).all(1)
    else:
        stable &= sorted_now.sum(1) == completed
    if category.condition == "grasped":
        return stable & (_pinched(env, sort.TASK.objects, contacts) & touching).any(1)
    empty = (arm_term(env)._gripper_goal[:, 0] == 0) & ~touching.any(1)
    if category.condition == "pregrasp":
        between = [_between_pads(env, name, contacts.pad_ids) for name in sort.TASK.objects]
        empty &= torch.stack(between, 1).any(1)
    return stable & empty


def _sweep_closing_ok(env, contacts, start):
    # At command 13 the saved tendon is still closing. Require both pads
    # to engage by the end of the hold and keep the handle centred throughout.
    arm = arm_term(env)
    position = env.scene["broom"].data.root_link_pos_w
    target = arm._gripper_target[:, 0]
    partial = (target > arm.cfg.gripper_open) & (target < arm.cfg.gripper_closed)
    tick = env.episode_length_buf
    return (
        _between_pads(env, "broom", contacts.pad_ids)
        & ((position - start).norm(dim=-1) < DRIFT_LIMIT)
        & (arm._gripper_goal[:, 0] == arm.cfg.gripper_closed)
        & ((tick > 0) | partial)
        & ((tick < 10) | ((contacts.touches & 3) == 3))
    )


def _category_ok(env, obj, category, contacts, start):
    if obj == "broom" and category.condition == "closing":
        return _sweep_closing_ok(env, contacts, start)
    if obj == "circle":
        return _shape_ok(env, category, contacts, start)
    if obj == "cube_red":
        return _sort_ok(env, category, contacts, start)
    if obj in cups.CUPS:
        from clab.rl.tasks.cup_stack import hold_ok

        return hold_ok(env, obj, category, contacts, start, DRIFT_LIMIT)
    if obj == "pod":
        from clab.rl.tasks.drawer.binding import category_ok

        return category_ok(env, category, contacts, start)
    entity = env.scene[obj].data
    if obj in ("knob", "cabinet"):
        stationary = _hinge_ok(env, obj, category, start)
    elif obj == "hook":
        hook_start, cube_start = start
        drift = env.scene["cube"].data.root_link_pos_w - cube_start
        stationary = (drift.norm(dim=-1) < DRIFT_LIMIT) & (
            (entity.root_link_pos_w - hook_start).norm(dim=-1) < DRIFT_LIMIT
        )
    else:
        delta = entity.root_link_pos_w - start
        stationary = (
            delta.norm(dim=-1) < DRIFT_LIMIT
            if category.condition in ("pregrasp", "approach")
            else delta[:, 2] > -DRIFT_LIMIT
        )
    if obj == "tee":
        from clab.rl.tasks.tee_place.binding import reset_region_ok

        stationary &= reset_region_ok(env, category, DRIFT_LIMIT)
    if obj == "gear":
        from clab.rl.tasks.gear_mesh.binding import reset_region_ok

        stationary &= reset_region_ok(env, category, DRIFT_LIMIT)
    if obj == "nut":
        from clab.rl.tasks.square.binding import reset_region_ok

        stationary &= reset_region_ok(env, category, DRIFT_LIMIT)
    if obj == "mug" and category.phase == "thread":
        from clab.rl.tasks.mug_hang.binding import handle_threaded

        stationary &= handle_threaded(env)
    # Native sensors cover cubes, not the hook or broom handles; read pad contacts directly.
    if category.condition == "approach":
        touching = contacts.touches != 0 if obj in ("hook", "broom") else robot_touches(env, obj)
        return stationary & (arm_term(env)._gripper_goal[:, 0] == 0) & ~touching
    between = _between_pads(env, obj, contacts.pad_ids)
    if category.condition == "pregrasp":
        return between & stationary & (arm_term(env)._gripper_goal[:, 0] == 0)
    if obj in ("hook", "broom"):
        return between & stationary & ((contacts.touches & 3) == 3)
    return between & stationary & (contacts.touches == 3) & robot_touches(env, obj)


def _hold(env, contacts, obj, category):
    arm = arm_term(env)
    _, rotation = arm.tcp_pose()
    action = torch.zeros_like(arm.raw_action)
    action[:, 6:7] = torch.where(arm._gripper_goal == arm.cfg.gripper_open, 1.0, -1.0)
    entity = env.scene[obj].data
    hinge = obj in ("knob", "cabinet")
    if obj == "circle":
        start = _shape_start(env, category)
    elif obj == "cube_red":
        start = _sort_positions(env, sort.TASK.objects)
    elif hinge:
        start = entity.joint_pos[:, 0].clone(), planar_yaw(rotation) - math.pi
    elif obj in cups.CUPS:
        start = {name: env.scene[name].data.root_link_pos_w.clone() for name in cups.CUPS}
    else:
        start = entity.root_link_pos_w.clone()
        if obj == "hook":
            start = start, env.scene["cube"].data.root_link_pos_w.clone()

    def minimum_distance(env):
        return contacts.observe()

    # mjlab calls per_substep metrics after physics, when the contacts that were
    # used by the solver are still available. The following forward() at a policy
    # boundary supplies the contacts of the integrated endpoint.
    previous_metrics = env.metrics_manager
    env.metrics_manager = MetricsManager(
        {"object_distance": MetricsTermCfg(func=minimum_distance, per_substep=True)}, env
    )
    previous_mode = arm.cfg.input_mode
    try:
        # The native term reanchors each zero delta at that step's measured TCP.
        arm.cfg.input_mode = "relative"
        contacts.minimum.zero_()
        condition = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        for t in range(11):
            if t:
                env.step(action)
                if obj == "pod":
                    # The collector's native environment has no success termination.
                    env.cfg.events["reset"].params["task"].success(env)
            contacts.touches.zero_()
            contacts.observe()
            condition &= _category_ok(env, obj, category, contacts, start)
        if hinge:
            condition &= entity.joint_vel[:, 0].abs() <= 0.1
        return condition
    finally:
        arm.cfg.input_mode = previous_mode
        env.metrics_manager = previous_metrics


@torch.no_grad()
def _validate_rows(env, rows, category):
    task = env.cfg.events["reset"].params["task"]
    if not isinstance(category, Category):
        category = categories_for(task.name)[category]
    obj = {"hook_pull": "hook", "sweep": "broom"}.get(task.name, task.objects[0])
    if task.name == "cup_stack":
        obj = "small" if "small" in category.phase else "middle"
    if obj == "pod":
        from clab.rl.tasks.drawer.binding import DrawerHoldContacts

        contacts = DrawerHoldContacts(env, obj)
    else:
        contacts = HoldContacts(env, obj)
    count = len(rows["qpos"])
    stopped = torch.zeros(count, dtype=torch.bool, device=env.device)
    penetrated = torch.zeros_like(stopped)
    condition_failed = torch.zeros_like(stopped)
    ids = torch.arange(env.num_envs, device=env.device)
    for first in range(0, count, env.num_envs):
        remaining = torch.arange(first, min(first + env.num_envs, count), device=env.device)
        while len(remaining):
            # Every world needs a valid hold target, even in a short batch.
            padded = remaining[ids.clamp(max=len(remaining) - 1)]
            restore(env, ids, {k: v.index_select(0, padded.to(v.device)) for k, v in rows.items()})
            try:
                condition = _hold(env, contacts, obj, category)
            except ImpedanceStop:
                culprits = arm_term(env).stopped()
                if not culprits.any():
                    raise
                stopped[padded[culprits]] = True
                # Native imp aborts inside a substep. Restart the unaffected
                # snapshots to give them exactly the same complete test.
                remaining = remaining[~stopped[remaining]]
                continue
            n = len(remaining)
            penetrated[remaining] = contacts.minimum[:n] < -PENETRATION_LIMIT
            condition_failed[remaining] = ~condition[:n]
            break
    return {
        "accepted": ~(stopped | penetrated | condition_failed),
        "stopped": stopped,
        "penetrated": penetrated,
        "condition_failed": condition_failed,
    }


def validate_detailed(env, rows, category):
    """Hold each row for ten complete policy steps; return possibly overlapping failure masks."""
    if env.sim.wp_device.is_cpu:
        return _validate_rows(env, rows, category)
    # mjlab shares MuJoCo arrays between Warp and torch. Use the physics stream
    # throughout the hold so the contact kernel sees each substep before the next.
    caller = torch.cuda.current_stream(env.device)
    physics = torch.cuda.ExternalStream(
        wp.get_stream(env.sim.wp_device).cuda_stream, device=env.device
    )
    physics.wait_stream(caller)
    try:
        with torch.cuda.stream(physics):
            return _validate_rows(env, rows, category)
    finally:
        caller.wait_stream(physics)


def validate(env, rows, category):
    """Restore packed rows and return the Boolean acceptance mask on the simulation device."""
    return validate_detailed(env, rows, category)["accepted"]
