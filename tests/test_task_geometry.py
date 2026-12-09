"""Verify imagined geometry against seeded KUKA expert episodes and float32 autograd.

Use the installed branch interpreter from the repository root (GPU for capture, CPU for comparison).
    uv run python tests/test_task_geometry.py capture box_in_bin --worlds 32 --first-seed 0 --out runs/wpd/box.pt
    uv run python tests/test_task_geometry.py compare runs/wpd/box.pt
    uv run pytest -q tests/test_task_geometry.py
Capture writes the requested tensor file in an existing directory, replacing it if present.
Each post-action state is in iiwa_link_0, SI, wxyz. The capture samples the native predicate once.
"""

import argparse
import importlib
import json
import math
from pathlib import Path

import torch

from clab.cell.control import POLICY_DT
from clab.env.make import make_env, reset_episodes, success_steps
from clab.env.task import REST_ANGULAR, REST_LINEAR, robot_touches, rotation_z
from clab.expert import top_down
from clab.rl import task_geometry as g
from clab.rl.tasks.banana import geometry as banana_geometry
from clab.rl.tasks.box_in_bin import geometry as box_in_bin_geometry
from clab.rl.tasks.door_open import geometry as door_open_geometry
from clab.rl.tasks.knob_turn import geometry as knob_turn_geometry
from clab.rl.tasks.shelf_place import geometry as shelf_place_geometry
from clab.tasks import load_task
from clab.tasks.door_open import task as door_task

ENTITIES = {
    "box_in_bin": ("box", "bin"),
    "banana": ("banana", "plate"),
    "shelf_place": ("bowl", "shelf"),
    "knob_turn": ("knob", "knob"),
    "door_open": ("cabinet", "cabinet"),
}


def native_simple(env, name, task):
    obj, fixture = (env.scene[key].data for key in ENTITIES[name])
    d = obj.root_link_pos_w - fixture.root_link_pos_w
    if name == "box_in_bin":
        yaw = task._yaw(fixture)
        x = yaw.cos() * d[:, 0] + yaw.sin() * d[:, 1]
        y = -yaw.sin() * d[:, 0] + yaw.cos() * d[:, 1]
        result = dict(
            ref_x=x.abs() < task.INNER[0],
            ref_y=y.abs() < task.INNER[1],
            ref_height=(d[:, 2] - task.FLOOR - task.BOX_HALF_HEIGHT).abs() < 0.015,
            ref_supported=env.scene["box_support"].data.found.flatten(1).any(1),
        )
    else:
        result = dict(
            ref_xy=d[:, :2].norm(dim=-1) < task.XY_TOLERANCE,
            ref_above=d[:, 2] > task.HEIGHT_RANGE[0],
            ref_below=d[:, 2] < task.HEIGHT_RANGE[1],
            ref_supported=task._contact(env.scene["banana_plate"].data),
        )
    result.update(
        ref_linear_slow=obj.root_link_lin_vel_w.norm(dim=-1) <= REST_LINEAR,
        ref_angular_slow=obj.root_link_ang_vel_w.norm(dim=-1) <= REST_ANGULAR,
        ref_released=~robot_touches(env, ENTITIES[name][0]),
    )
    return result


@torch.inference_mode()
def capture(name, first_seed, worlds, device, out):
    task = load_task(name)
    native = importlib.import_module(f"clab.tasks.{name}.task")
    env = make_env(task, num_envs=worlds, device=device, controller="imp")
    try:
        seeds = reset_episodes(env, list(range(first_seed, first_seed + worlds)))
        expert = task.expert(env)
        expert.vary(1.0, seeds)
        expert.reset()
        obj, fixture = (env.scene[key].data for key in ENTITIES[name])
        model = env.sim.mj_model
        ids = [
            model.geom(f"robot/gripper_{side}_pad{i}").id
            for side in ("left", "right")
            for i in (1, 2)
        ]
        steps = round(task.horizon_s / POLICY_DT)
        frames = {}
        for step in range(steps):
            env.step(expert.act())
            physical = task.success(env)
            expert.ctx.update()
            ctx = expert.ctx
            p, yaw = native.grasp(ctx)
            row = dict(
                fixture_pos=fixture.root_link_pos_w,
                fixture_quat=fixture.root_link_quat_w,
                tcp_pos=ctx.position,
                tcp_rot=ctx.rotation,
                native_success=physical,
                ref_grasp_pos=p,
                ref_grasp_rot=top_down(yaw),
                pad_pos=env.sim.data.geom_xpos[:, ids],
                pad_rot=env.sim.data.geom_xmat[:, ids].reshape(worlds, 4, 3, 3),
            )
            if name in ("knob_turn", "door_open"):
                row.update(hinge_q=fixture.joint_pos[:, 0], hinge_dq=fixture.joint_vel[:, 0])
                row.update(
                    native_knob(env, expert) if name == "knob_turn" else native_door(env, expert)
                )
            else:
                row.update(
                    obj_pos=obj.root_link_pos_w,
                    obj_quat=obj.root_link_quat_w,
                    linear_vel=obj.root_link_lin_vel_w,
                    angular_vel=obj.root_link_ang_vel_w,
                    ref_goal_pos=native.goal(ctx),
                )
                row.update(
                    native_shelf(env, expert)
                    if name == "shelf_place"
                    else native_simple(env, name, native)
                )
            for key, value in row.items():
                frames.setdefault(key, []).append(value.to("cpu", copy=True))
            if (step + 1) % 100 == 0 or step == 0:
                print(f"{name} {step + 1}/{steps}", flush=True)
        torch.save(
            dict(
                task=name,
                seeds=seeds,
                pad_half=torch.tensor(model.geom_size[ids]).float(),
                frames={k: torch.stack(v) for k, v in frames.items()},
            ),
            out,
        )
    finally:
        env.close()


def native_shelf(env, expert):
    """Decompose each check in shelf_place's native success after the policy step."""
    from clab.tasks.shelf_place import task as native

    bowl = env.scene["bowl"].data
    local = native._local(env, bowl.root_link_pos_w)
    q = bowl.root_link_quat_w
    return dict(
        ref_x=(local[:, 0] - native.TOP_X).abs() < native.TOP_SIZE[0] / 2,
        ref_y=local[:, 1].abs() < native.TOP_SIZE[1] / 2,
        ref_height=(local[:, 2] - native.TOP_Z).abs() <= native.HEIGHT_TOL,
        ref_upright=1 - 2 * (q[:, 1].square() + q[:, 2].square()) >= native.TILT_COS,
        ref_linear_slow=bowl.root_link_lin_vel_w.norm(dim=-1) <= REST_LINEAR,
        ref_angular_slow=bowl.root_link_ang_vel_w.norm(dim=-1) <= REST_ANGULAR,
        ref_supported=env.scene["bowl_support"].data.found.flatten(1).any(1),
        ref_released=~robot_touches(env, "bowl"),
    )


def native_knob(env, expert):
    """Read MuJoCo's moving body/stripe poses and CLab's signed turn and success terms."""
    from clab.tasks.knob_turn import task as knob

    ctx = expert.ctx
    pos, rot = ctx.pose("knob", "knob")
    stripe = env.sim.mj_model.geom("knob/stripe_collision_0").id
    error = knob.error(env)
    angle = knob.goal_angle(env)
    goal_dir = torch.stack((angle.cos(), angle.sin(), torch.zeros_like(angle)), -1)
    abs_error = error.abs()
    result = {
        "ref_knob_p": pos,
        "ref_knob_r": rot,
        "ref_stripe_p": env.sim.data.geom_xpos[:, stripe],
        "ref_stripe_r": env.sim.data.geom_xmat[:, stripe].reshape(-1, 3, 3),
        "ref_goal_dir": goal_dir,
        "ref_angle_error": error,
        "ref_goal_q": env.scene["knob"].data.joint_pos[:, 0] + error,
        "ref_transport": ((1 - (abs_error / 0.5).tanh()) + (1 - (abs_error / 0.05).tanh())) / 2,
    }
    result.update({"ref_" + key: value for key, value in knob.success_terms(env).items()})
    # A pre-grasp phase has no turn plan. Once grasp has latched, compare its slip correction.
    if "pick_goal_r" in ctx.memo:
        picked = expert.index >= next(
            i for i, phase in enumerate(expert.phases) if phase.name == "pick_approach"
        )
        result.update(
            ref_planned=knob._turn(ctx), grasp_latch=ctx.memo["pick_goal_r"], has_plan=picked
        )
    else:
        result.update(
            ref_planned=torch.zeros_like(error),
            grasp_latch=rot,
            has_plan=torch.zeros_like(error).bool(),
        )
    return result


def native_door(env, expert):
    """Measured door, collision pull bar, native final swing and cabinet contact at one completed step."""
    from clab.env.task import rotation_z
    from clab.tasks.door_open import task as native

    ctx = expert.ctx
    body, rotation = ctx.pose("cabinet", "door")
    gid = env.sim.mj_model.geom("cabinet/handle_collision_0").id
    bar_pos = env.sim.data.geom_xpos[:, gid]
    bar_rot = env.sim.data.geom_xmat[:, gid].reshape(-1, 3, 3)
    remaining = native.swing_angle(ctx)
    turn = rotation_z(remaining)
    hinge = native.hinge_point(ctx)
    data = env.scene["cabinet"].data
    return {
        "ref_body_pos": body,
        "ref_body_rot": rotation,
        "ref_bar_pos": bar_pos,
        "ref_bar_rot": bar_rot,
        "ref_goal_pos": hinge + (turn @ (bar_pos - hinge).unsqueeze(-1)).squeeze(-1),
        "ref_goal_rot": turn @ bar_rot,
        "ref_swing": remaining,
        "ref_open": data.joint_pos[:, 0] >= native.SUCCESS_ANGLE,
        "ref_still": data.joint_vel[:, 0].abs() <= 0.1,
        "ref_released": ~robot_touches(env, "cabinet"),
    }


class Metrics:
    """Accumulate per-world errors without averaging away threshold disagreements."""

    def __init__(self):
        self.poses = {}
        self.exact_errors = {}
        self.confusion = {}
        self.candidates = []
        self.values = {}

    def pose(self, name, actual, expected):
        p, r = actual
        target, rotation = expected
        assert (r is None) == (rotation is None), name
        errors = self.poses.setdefault(name, {})
        pos = (p.double() - target.double()).norm(dim=-1).max().item()
        assert math.isfinite(pos), name
        errors["m"] = max(pos, errors.get("m", 0))
        if r is not None:
            diff = r.double() @ rotation.double().transpose(-1, -2)
            skew = diff - diff.transpose(-1, -2)
            sine = torch.stack((skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]), dim=-1).norm(dim=-1)
            cosine = diff.diagonal(dim1=-1, dim2=-2).sum(-1) - 1
            angle = torch.atan2(sine, cosine).max().item()
            assert math.isfinite(angle), name
            errors["rad"] = max(angle, errors.get("rad", 0))

    def value(self, name, actual, expected):
        error = (actual.double() - expected.double()).abs().max().item()
        assert math.isfinite(error), name
        self.values[name] = max(error, self.values.get(name, 0))

    def exact(self, name, predicted, reference):
        self.exact_errors[name] = self.exact_errors.get(name, 0) + int(
            (predicted != reference).sum()
        )

    def proxy(self, name, predicted, reference):
        if name == "candidate":
            self.candidates.append(predicted)
        counts = self.confusion.setdefault(name, [0, 0, 0, 0])
        # Order: both true, surrogate only, native only, both false.
        for i, mask in enumerate(
            (
                predicted & reference,
                predicted & ~reference,
                ~predicted & reference,
                ~predicted & ~reference,
            )
        ):
            counts[i] += int(mask.sum())


def check_simple(name, row, metrics):
    p, q = row["obj_pos"], row["obj_quat"]
    f, v = row["fixture_pos"], row["fixture_quat"]
    linear, angular = row["linear_vel"], row["angular_vel"]
    if name == "box_in_bin":
        grasp, goal = box_in_bin_geometry.box_grasp_pose(p, q), box_in_bin_geometry.box_goal(f)
        terms = box_in_bin_geometry.box_success_geometry(p, f, v, linear, angular)
        margins = box_in_bin_geometry.box_contact_margins(p, q, f, v, row["pads"])
    else:
        grasp, goal = banana_geometry.banana_grasp_pose(p, q), banana_geometry.banana_goal(q, f)
        terms = banana_geometry.banana_success_geometry(p, f, linear, angular)
        margins = banana_geometry.banana_contact_margins(p, q, f, v, row["pads"])
    metrics.pose("grasp", grasp, (row["ref_grasp_pos"], row["ref_grasp_rot"]))
    metrics.pose("goal", goal, (row["ref_goal_pos"], None))
    for key, mask in terms.items():
        metrics.exact(key, mask, row["ref_" + key])
    contacts = g.contact_flags(margins)
    for key, mask in contacts.items():
        metrics.proxy(key, mask, row["ref_" + key])
    geometry = torch.stack(tuple(terms.values())).all(0)
    metrics.exact(
        "candidate", geometry & row["ref_supported"] & row["ref_released"], row["native_success"]
    )
    metrics.proxy(
        "candidate", geometry & contacts["supported"] & contacts["released"], row["native_success"]
    )


@torch.no_grad()
def compare_file(file, device="cpu"):
    record = torch.load(file, map_location=device, weights_only=True)
    name, frames = record["task"], record["frames"]
    success = frames["native_success"]
    metrics = Metrics()
    for step in range(len(success)):
        row = {k: v[step] for k, v in frames.items()}
        row["pads"] = row["pad_pos"], row["pad_rot"], record["pad_half"]
        if name == "shelf_place":
            check_shelf(row, metrics)
        elif name == "knob_turn":
            check_knob(row, metrics)
        elif name == "door_open":
            check_door(row, metrics)
        else:
            check_simple(name, row, metrics)
    held = success.unfold(0, success_steps(), 1).all(-1).any(0)
    proxy_held = torch.stack(metrics.candidates).unfold(0, success_steps(), 1).all(-1).any(0)
    report = dict(
        task=name,
        seeds=record["seeds"],
        steps=success.shape[0],
        observations=success.numel(),
        native_held=int(held.sum()),
        proxy_held=int(proxy_held.sum()),
        native_positive=int(success.sum()),
        poses=metrics.poses,
        values=metrics.values,
        exact=metrics.exact_errors,
        confusion=metrics.confusion,
    )
    print(json.dumps(report), flush=True)
    assert all(e <= 1e-5 for e in metrics.values.values()), metrics.values
    assert not any(metrics.exact_errors.values()), metrics.exact_errors
    assert all(e["m"] <= 1e-5 and e.get("rad", 0) <= 1e-4 for e in metrics.poses.values()), (
        metrics.poses
    )


def test_simple_gradients():
    rng = torch.Generator(device=torch.get_default_device()).manual_seed(91)
    n = 16
    p, f, lin, ang = (torch.randn(n, 3, generator=rng) for _ in range(4))
    q, fq = (torch.randn(n, 4, generator=rng) for _ in range(2))
    c = torch.randn(n, 4, 3, generator=rng)
    pq = torch.randn(n, 4, 4, generator=rng)
    q[:3] = q.new_tensor(((0, 0, 0, 0), (1, 0, 1, 0), (1, 0, 0, 0)))
    fq[:3] = q[:3]
    p[:3] = f[:3]
    lin[:3] = ang[:3] = 0
    pq[:3] = q[:3, None]
    c[:3] = p[:3, None]
    inputs = (p, f, q, fq, lin, ang, c, pq)
    for v in inputs:
        v.requires_grad_()
    pads = c, g.quat_matrix(pq), torch.full((4, 3), 0.005)
    continuous = [
        *box_in_bin_geometry.box_grasp_pose(p, q),
        *banana_geometry.banana_grasp_pose(p, q),
        box_in_bin_geometry.box_goal(f)[0],
        banana_geometry.banana_goal(q, f)[0],
        g.grasp_angle(g.quat_matrix(q), g.quat_matrix(fq)),
    ]
    for margins in (
        box_in_bin_geometry.box_success_margins(p, f, fq, lin, ang),
        banana_geometry.banana_success_margins(p, f, lin, ang),
        box_in_bin_geometry.box_contact_margins(p, q, f, fq, pads),
        banana_geometry.banana_contact_margins(p, q, f, fq, pads),
    ):
        for margin in margins.values():
            gate = g.straight_through_gate(margin >= 0, margin, 0.01)
            assert torch.equal(gate.detach(), (margin >= 0).float())
            continuous.extend((gate, margin))
    assert all(torch.isfinite(v).all() for v in continuous)
    grads = torch.autograd.grad(sum(v.sum() for v in continuous), inputs)
    assert all(grad.isfinite().all() for grad in grads)


def test_grasp_symmetry():
    # Swapping jaws around a fixed pinch point has zero orientation cost.
    target = top_down(torch.tensor([0.5, -0.25]))
    swap = g.grasp_symmetries(target)[1]
    torch.testing.assert_close(g.grasp_angle(target @ swap, target), torch.zeros(2))
    torch.testing.assert_close(
        g.grasp_angle(torch.eye(3).expand_as(target), target), torch.full((2,), math.pi)
    )


def test_continuous_knob_symmetry():
    twist = torch.tensor([0.25, -1.5, math.pi], requires_grad=True)
    frame = top_down(torch.zeros_like(twist))
    rotations = frame @ knob_turn_geometry.knob_grasp_symmetries(twist)
    continuous = g.grasp_angle(rotations, frame, axial=True)
    torch.testing.assert_close(continuous, torch.zeros_like(twist))
    assert float(g.grasp_angle(rotations, frame)[0].detach()) > 0.2
    assert torch.autograd.grad(continuous.sum(), twist)[0].isfinite().all()


def test_box_separation_axes():
    # Two skew rods have overlapping projections on all face normals; only an edge axis separates them.
    eye = torch.eye(3)[None]
    c = math.sqrt(0.5)
    rotation_y = torch.tensor(((c, 0, c), (0, 1, 0), (-c, 0, c)))
    rotated = rotation_z(torch.tensor([math.pi / 4])) @ rotation_y
    half = torch.tensor([[0.01, 0.01, 0.04]])
    centre = torch.zeros(1, 3)
    solid = (centre, half, eye)
    probes = (centre[:, None], eye[:, None], half)
    gap = g.pad_gaps_at_pose(probes, (torch.tensor([[0.04, 0.04, 0.0]]), rotated), solid)
    torch.testing.assert_close(gap, gap.new_full((1, 1), 0.01 * c))
    depth = g.pad_gaps_at_pose(probes, (centre, eye), solid)
    torch.testing.assert_close(depth, depth.new_full((1, 1), -0.02))


def test_mesh_projection_refines_each_box_before_union():
    """One box clears the projected hull, the other clears a face of its rotated enclosure."""
    identity = torch.eye(3)[None]
    origin = torch.zeros(1, 3)
    diagonal = rotation_z(torch.tensor([math.pi / 4]))
    probe = origin[:, None], diagonal[:, None], torch.tensor([[1.0, 0.05, 0.04]])
    centres = torch.tensor([[0.5, 0.5, 0.0], [-0.4, 0.0, 0.0]])
    half = torch.full((2, 3), 0.05)
    boxes = centres, half, identity.expand(2, -1, -1)
    # The hull occupies x in [-1, 0.1] inside its enclosure's long axis. Its
    # support intervals on the common obstacle axes are known at 45 degrees.
    c = math.sqrt(0.5)
    lower = torch.tensor([-1.05 * c, -1.05 * c, -0.04])
    upper = torch.tensor([0.15 * c, 0.15 * c, 0.04])
    face_gaps = (torch.maximum(lower - centres, centres - upper) - half).amax(-1)
    assert face_gaps[0] > 0 and face_gaps[1] < 0
    assert g.pad_gaps_at_pose(probe, (origin, identity), boxes).item() < 0
    refined = g.pad_gaps_at_pose(probe, (origin, identity), boxes, face_gaps[None, None])
    torch.testing.assert_close(refined, refined.new_full((1, 1), 0.3 * c - 0.05))


def test_collider_cache_from_inference_to_gradients():
    # Real capture may initialize asset constants in inference mode before an actor backward.
    g.part_boxes.cache_clear()
    with torch.inference_mode():
        boxes = g.part_boxes("banana", "banana")
    assert not any(t.is_inference() for t in boxes)


def check_shelf(row, metrics):
    p, q, f, v = (row[k] for k in ("obj_pos", "obj_quat", "fixture_pos", "fixture_quat"))
    metrics.pose("grasp", shelf_place_geometry.shelf_grasp_pose(p, f), (row["ref_grasp_pos"], row["ref_grasp_rot"]))
    metrics.pose("goal", shelf_place_geometry.shelf_goal(q, f, v), (row["ref_goal_pos"], None))
    terms = shelf_place_geometry.shelf_success_geometry(p, q, f, v, row["linear_vel"], row["angular_vel"])
    for name, value in terms.items():
        metrics.exact(name, value, row["ref_" + name])
    contacts = g.contact_flags(shelf_place_geometry.shelf_contact_margins(p, q, f, v, row["pads"]))
    for name, value in contacts.items():
        metrics.proxy(name, value, row["ref_" + name])
    placed = torch.stack(tuple(terms.values())).all(0)
    metrics.exact(
        "candidate", placed & row["ref_supported"] & row["ref_released"], row["native_success"]
    )
    metrics.proxy(
        "candidate", placed & contacts["supported"] & contacts["released"], row["native_success"]
    )


def test_shelf_gradients():
    """Test the origin, collinear target choice, level/tilted foot rings and coincident geometry."""
    rng = torch.Generator(device=torch.get_default_device()).manual_seed(732)
    n = 16
    p, f, lin, ang = (torch.randn(n, 3, generator=rng) for _ in range(4))
    q, v = (
        torch.nn.functional.normalize(torch.randn(n, 4, generator=rng), dim=-1) for _ in range(2)
    )
    pad_rot = torch.nn.functional.normalize(torch.randn(n, 4, 4, generator=rng), dim=-1)
    pad_pos = torch.randn(n, 4, 3, generator=rng)
    q[:3] = q.new_tensor(((0, 0, 0, 0), (1, 0, 0, 0), (0.5, 0.5, 0.5, 0.5)))
    v[:3] = q[:3]
    p[:3] = f[:3] = 0
    lin[:3] = ang[:3] = 0
    pad_pos[:3] = p[:3, None]
    pad_rot[:3] = q[:3, None]
    inputs = (p, q, f, v, lin, ang, pad_pos, pad_rot)
    for value in inputs:
        value.requires_grad_()
    pads = pad_pos, g.quat_matrix(pad_rot), p.new_full((4, 3), 0.01)
    margins = shelf_place_geometry.shelf_success_margins(p, q, f, v, lin, ang)
    contacts = shelf_place_geometry.shelf_contact_margins(p, q, f, v, pads)
    values = (
        *shelf_place_geometry.shelf_grasp_pose(p, f),
        shelf_place_geometry.shelf_goal(q, f, v)[0],
        *margins.values(),
        *contacts.values(),
    )
    assert all(value.isfinite().all() for value in values)
    grads = torch.autograd.grad(sum(value.sum() for value in values), inputs)
    assert all(grad.isfinite().all() for grad in grads)


def check_knob(row, metrics):
    p, q, a, v = (row[k] for k in ("fixture_pos", "fixture_quat", "hinge_q", "hinge_dq"))
    pose = knob_turn_geometry.knob_grasp_pose(p, q, a)
    metrics.pose("grasp", pose, (row["ref_grasp_pos"], row["ref_grasp_rot"]))
    metrics.pose("key_frame", knob_turn_geometry.knob_key_frame(p, q, a), (row["ref_knob_p"], row["ref_knob_r"]))
    metrics.pose("stripe", knob_turn_geometry.knob_stripe_pose(p, q, a), (row["ref_stripe_p"], row["ref_stripe_r"]))
    goal_q, direction = knob_turn_geometry.knob_goal(p, q, a)
    metrics.value("goal_joint_rad", goal_q, row["ref_goal_q"])
    metrics.value("goal_direction", direction, row["ref_goal_dir"])
    error = knob_turn_geometry.knob_angle_error(p, q, a)
    metrics.value("signed_error_rad", error, row["ref_angle_error"])
    planned = knob_turn_geometry.knob_planned_turn(row["grasp_latch"], error)
    metrics.value(
        "slip_corrected_turn_rad",
        (planned - row["ref_planned"]).where(row["has_plan"], 0),
        torch.zeros_like(a),
    )
    metrics.value("transport", knob_turn_geometry.knob_transport(p, q, a), row["ref_transport"])
    geom = knob_turn_geometry.knob_success_geometry(p, q, a, v)
    for key, value in geom.items():
        metrics.exact(key, value, row["ref_" + key])
    released = knob_turn_geometry.knob_release_margin(p, q, a, row["pads"]) > 0
    metrics.proxy("released", released, row["ref_released"])
    candidate = geom["on_mark"] & geom["still"]
    metrics.exact("native_candidate", candidate & row["ref_released"], row["native_success"])
    metrics.proxy("candidate", candidate & released, row["native_success"])


def test_knob_gradients():
    gen = torch.Generator(device=torch.get_default_device()).manual_seed(302)

    def sample(*shape):
        return torch.randn(shape, generator=gen).requires_grad_()

    p, q = sample(8, 3), sample(8, 4)
    a, v = sample(8), sample(8)
    pad_p, pad_q = sample(8, 4, 3), sample(8, 4, 4)
    with torch.no_grad():
        p[0] = 0
        q[0] = 0
        p[1] = p.new_tensor((1, 0, 0))
        q[1] = q.new_tensor((1, 0, 0, 0))
        a[:2] = a.new_tensor((0, math.pi))
        v[0] = 0
        pad_q[0] = 0
    pads = pad_p, g.quat_matrix(pad_q), p.new_full((4, 3), 0.005)
    error = knob_turn_geometry.knob_angle_error(p, q, a)
    grasp = knob_turn_geometry.knob_grasp_pose(p, q, a)
    terms = [
        *knob_turn_geometry.knob_key_frame(p, q, a),
        *knob_turn_geometry.knob_stripe_pose(p, q, a),
        *knob_turn_geometry.knob_goal(p, q, a),
        *grasp,
        knob_turn_geometry.knob_goal_angle(p),
        error,
        knob_turn_geometry.knob_planned_turn(grasp[1], error),
        knob_turn_geometry.knob_transport(p, q, a),
        *knob_turn_geometry.knob_success_margins(p, q, a, v).values(),
        knob_turn_geometry.knob_release_margin(p, q, a, pads),
    ]
    assert all(x.isfinite().all() for x in terms)
    grads = torch.autograd.grad(sum(x.sum() for x in terms), (p, q, a, v, pad_p, pad_q))
    assert all(x.isfinite().all() for x in grads)


def check_door(row, metrics):
    fixture_pos = row["fixture_pos"]
    fixture_quat = row["fixture_quat"]
    q, dq = row["hinge_q"], row["hinge_dq"]
    args = fixture_pos, fixture_quat, q
    metrics.pose("body", door_open_geometry.door_body_pose(*args), (row["ref_body_pos"], row["ref_body_rot"]))
    metrics.pose("bar", door_open_geometry.door_key_frame(*args), (row["ref_bar_pos"], row["ref_bar_rot"]))
    metrics.pose("grasp", door_open_geometry.door_grasp_pose(*args), (row["ref_grasp_pos"], row["ref_grasp_rot"]))
    metrics.pose("goal", door_open_geometry.door_goal(*args), (row["ref_goal_pos"], row["ref_goal_rot"]))
    metrics.value("goal_angle_rad", door_open_geometry.door_goal_q(q), q - row["ref_swing"])
    metrics.value("swing_rad", door_open_geometry.door_swing_angle(q), row["ref_swing"])
    metrics.value(
        "transport",
        door_open_geometry.door_transport(q),
        0.5 * (2 - (row["ref_swing"].abs() / 0.5).tanh() - (row["ref_swing"].abs() / 0.05).tanh()),
    )
    terms = door_open_geometry.door_success_geometry(q, dq)
    for name, term in terms.items():
        metrics.exact(name, term, row["ref_" + name])
    released = door_open_geometry.door_contact_surrogates(*args, row["pads"])["released"]
    metrics.proxy("released", released, row["ref_released"])
    geometry = terms["open"] & terms["still"]
    metrics.exact("native_candidate", geometry & row["ref_released"], row["native_success"])
    metrics.proxy("candidate", geometry & released, row["native_success"])


def test_door_boundaries_and_gradients():
    rng = torch.Generator(device=torch.get_default_device()).manual_seed(402)
    n = 16
    p, quat = torch.randn(n, 3, generator=rng), torch.randn(n, 4, generator=rng)
    q, dq = torch.randn(n, generator=rng), torch.randn(n, generator=rng)
    centres, pad_q = torch.randn(n, 4, 3, generator=rng), torch.randn(n, 4, 4, generator=rng)
    quat[:3] = quat.new_tensor(((0, 0, 0, 0), (1, 0, 1, 0), (1, 0, 0, 0)))
    p[:3] = centres[:3] = 0.0
    pad_q[:3] = quat[:3, None]
    q[:3] = q.new_tensor((0, door_task.SUCCESS_ANGLE, door_task.EXPERT_ANGLE))
    dq[:3] = dq.new_tensor((0.0, -0.1, 0.1))
    inputs = (p, quat, q, dq, centres, pad_q)
    for x in inputs:
        x.requires_grad_()
    pads = centres, g.quat_matrix(pad_q), centres.new_full((4, 3), 0.01)
    args = p, quat, q
    margins = door_open_geometry.door_success_margins(q, dq) | door_open_geometry.door_contact_margins(*args, pads)
    terms = door_open_geometry.door_success_geometry(q, dq)
    assert terms["open"][:3].tolist() == [False, True, True] and terms["still"][:3].all()
    outputs = (
        *door_open_geometry.door_body_pose(*args),
        *door_open_geometry.door_key_frame(*args),
        *door_open_geometry.door_goal(*args),
        *door_open_geometry.door_grasp_pose(*args),
        door_open_geometry.door_swing_angle(q),
        door_open_geometry.door_transport(q),
        *margins.values(),
    )
    assert all(x.isfinite().all() for x in outputs)
    assert all(
        x.isfinite().all() for x in torch.autograd.grad(sum(x.sum() for x in outputs), inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    record = sub.add_parser("capture")
    record.add_argument("task", choices=ENTITIES)
    record.add_argument("--first-seed", type=int, default=0)
    record.add_argument("--worlds", type=int, default=32)
    record.add_argument("--device", default="cuda")
    record.add_argument("--out", type=Path, required=True)
    compare = sub.add_parser("compare")
    compare.add_argument("files", type=Path, nargs="+")
    compare.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.operation == "capture":
        capture(args.task, args.first_seed, args.worlds, args.device, args.out)
    else:
        for file in args.files:
            compare_file(file, args.device)
