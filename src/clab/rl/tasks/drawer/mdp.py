"""KUKA Drawer dynamics, ordered process and imagined rewards.

Use `DrawerMDP(gripper, context_fields).integrate(state, delta, action, context)`.
The model predicts the pod and slide. The process advances once on the predicted
endpoint; real steps use the vendored contact sensors and native process instead.
Lengths are metres in iiwa_link_0, rotations are continuous matrix columns, and
speeds are per second.
"""

from dataclasses import dataclass

import torch

from clab.cell.control import POLICY_DT
from clab.control.arm import rotation_vector
from clab.rl.kinematics import IiwaKinematics, spring_load
from clab.rl.kuka_mdp import (
    _ANALYTIC_FIELDS,
    _BOOKKEEPING,
    _CONTROLLER_FIELDS,
    _OBJECT_FIELDS,
    _ROBOT_FIELDS,
    COMMAND_FIELDS,
    Fields,
    KukaMDP,
    actor_frame,
    six_to_matrix,
)
from clab.rl.task_geometry import straight_through_gate
from clab.rl.tasks.drawer import geometry as geo
from clab.tasks.drawer import task as native

_PREDICTED = _ROBOT_FIELDS + _OBJECT_FIELDS + (("slide_q", 1), ("slide_dq", 1)) + _CONTROLLER_FIELDS
_MODEL = _PREDICTED + _ANALYTIC_FIELDS
_PROCESS = tuple((key, 1) for key in geo.PROCESS_FIELDS)
_HORIZON = round(native.TASK.horizon_s / POLICY_DT)
_CLOSE_DISTANCE = 0.025


def _pick_waypoint(tcp, rotation, grasp, grasp_rotation):
    xy = (tcp[:, :2] - grasp[:, :2]).norm(dim=-1)
    # A half turn swaps the pads but puts the arm outside the expert carry
    # postures. Keep the same wrist orientation from approach through lift.
    angle = rotation_vector(grasp_rotation @ rotation.mT).norm(dim=-1)
    lift = 0.08 * (1 - torch.exp(-((xy / 0.04).square() + (angle / 0.35).square())))
    target = grasp + torch.stack((torch.zeros_like(lift), torch.zeros_like(lift), lift), -1)
    return target, lift, angle


def _panel_reach(tcp, end, stage):
    # The hand must clear the 74 mm rim with its fingers before descending
    # outside. The expert crosses at 110 mm. Only close progress should pay
    # for moving the slide, never moving the target towards a stationary hand.
    offset = torch.where(stage < 3, 0.02, 0.07)
    panel = geo.panel_target(end.fixture, end.fixture_rotation, end.slide.detach(), offset)
    x, y, z = geo.housing_local(tcp, panel, end.fixture_rotation).unbind(-1)
    clearance = 0.11 - native.PUSH_Z
    via_rim = torch.stack((x, y, z - clearance), -1).norm(dim=-1) + clearance
    direct = (tcp - panel).norm(dim=-1)
    distance = torch.where((stage == 2) & (x < 0), via_rim, direct)
    return 1 - torch.tanh(10 * distance)


def advance_process(fields, *, slide, pod_z, inside, grasped, contact):
    """Pure batched version of native Process.update; each row uses its PRE stage."""
    stage = fields["stage"]
    alive = ~fields["failed"].bool()
    lifting = alive & (stage == 0)
    releasing = alive & (stage == 1)
    pushing = alive & (stage == 2)
    grasped, inside, contact = grasped.bool(), inside.bool(), contact.bool()

    grasp_count = torch.where(lifting, (fields["grasp_count"] + 1) * grasped, fields["grasp_count"])
    confirmed = fields["confirmed"].bool() | (lifting & (grasp_count >= native.GRASP_STEPS))
    lifted = lifting & confirmed & grasped & (pod_z - fields["pod_z0"] >= native.MIN_POD_LIFT)

    release_count = torch.where(
        releasing, (fields["release_count"] + 1) * (~grasped & inside), fields["release_count"]
    )
    released = releasing & (release_count >= native.RELEASE_STEPS)
    close_q = torch.where(released, slide, fields["close_q"])
    pushed = fields["pushed"].bool() | (pushing & contact)
    failed = (
        ~alive
        | (lifting & fields["confirmed"].bool() & ~grasped)
        | (releasing & ~grasped & ~inside)
        | (pushing & (grasped | ~inside))
    )
    closed = (
        pushing
        & ~failed
        & pushed
        & (close_q - slide >= native.MIN_CLOSE_DELTA)
        & (slide <= native.CLOSED)
    )
    return {
        "stage": stage + (lifted | released | closed).to(stage.dtype),
        "pod_z0": fields["pod_z0"],
        "close_q": close_q,
        "grasp_count": grasp_count,
        "release_count": release_count,
        "confirmed": confirmed,
        "pushed": pushed,
        "failed": failed,
    }


@dataclass(frozen=True)
class _Endpoint:
    """Pose, hand geometry and contact proxies shared by process, final test and reward."""

    pod: torch.Tensor
    pod_rotation: torch.Tensor
    fixture: torch.Tensor
    fixture_rotation: torch.Tensor
    slide: torch.Tensor
    inside: torch.Tensor
    held: torch.Tensor
    opening: torch.Tensor
    between: torch.Tensor
    hand_boxes: tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class DrawerMDP(KukaMDP):
    task = "drawer"
    physical_frame_dim = 51 + 2
    frame_dim = physical_frame_dim + geo.PROCESS_OBS_DIM
    obs_dim = 5 * physical_frame_dim + geo.PROCESS_OBS_DIM
    state = Fields(_MODEL + _BOOKKEEPING + _PROCESS)
    delta = Fields((name, 3 if name == "object_rotation" else width) for name, width in _PREDICTED)
    state_dim = state.size
    delta_dim = delta.size
    # Process information comes only from the current masked observation. The critic
    # cannot infer a reset prefix from a stale reference or the episode clock.
    critic_state_dim = state.slices["clock"].start
    _process_start = state.slices["stage"].start

    def __init__(
        self,
        gripper,
        context_fields,
        *,
        max_steps=_HORIZON,
        required_steps=10,
        action_cfg=None,
        outside_release_penalty=0.5,
        inside_hold_cost=0.2,
        action_bound_weight=0.05,
        grasp_radius=0.03,
        far_reaching_scale=0.5,
        clearance_margin=0.0,
        slide_rest=0.03,
    ):
        super().__init__(
            gripper,
            context_fields,
            max_steps=max_steps,
            required_steps=required_steps,
            action_cfg=action_cfg,
        )
        self.input = Fields((*_MODEL, *COMMAND_FIELDS, *self.context.widths.items()))
        self.input_dim = self.input.size
        self.error_floor[self.delta.slices["slide_q"]] = 1e-3
        self.critic_std_floor = torch.zeros(self.critic_dim)
        # Drawer appends process_observation, with success_count / required_steps at -2.
        self.critic_std_floor[-2] = 1.0 / self.required_steps
        self.outside_release_penalty = outside_release_penalty
        self.inside_hold_cost = inside_hold_cost
        self.action_bound_weight = action_bound_weight
        self.grasp_radius = grasp_radius
        self.far_reaching_scale = far_reaching_scale
        self.clearance_margin = clearance_margin
        self.slide_rest = slide_rest

    def _process(self, state):
        return {key: self.state.get(state, key).squeeze(-1) for key in geo.PROCESS_FIELDS}

    def _observe_at_tcp(self, s, c, tcp):
        frame = actor_frame(
            *self._actor_poses(s, c),
            geo.clip_action_history(self.state.get(s, "previous_action")),
            self.state.get(s, "arm_q"),
            self.gripper.driver_angle(self.state.get(s, "gripper_q")),
            *tcp,
        )
        count = self.state.get(s, "success_count").squeeze(-1)
        return torch.cat(
            (
                frame,
                self.state.get(s, "slide_q"),
                self.state.get(s, "slide_dq"),
                geo.process_observation(self._process(s), count, self.required_steps),
            ),
            dim=-1,
        )

    @classmethod
    def critic_width(cls, context_dim):
        return cls.critic_state_dim + context_dim + cls.obs_dim

    def critic_features(self, s, c, obs):
        previous = self.state.slices["previous_action"]
        frames, process = obs.split((5 * self.physical_frame_dim, geo.PROCESS_OBS_DIM), -1)
        slide = self.state.get(s, "slide_q").squeeze(-1)
        return torch.cat(
            (
                s[..., : previous.start], geo.clip_action_history(s[..., previous]), c,
                frames, geo.critic_process(process, slide),
            ),
            -1,
        )

    def _append_frame(self, obs, frame):
        # Keep four physical frames. Even a one-tick-old release counter tells
        # whether the current push state followed a live release or a bank reset.
        return torch.cat((obs[..., self.physical_frame_dim : -geo.PROCESS_OBS_DIM], frame), -1)

    def advance_obs(self, obs, s1, a, c):
        return self._append_frame(obs, self.observe(s1, c))

    def integrate_command(self, s, delta, a, new, tendon):
        # World-model fitting uses only the physical/controller prefix. Imagination
        # additionally advances the process when the fixture context is available.
        return torch.cat(
            (super().integrate_command(s, delta, a, new, tendon), s[..., self._process_start :]), -1
        )

    def _pod_grasp(self, pod, rotation, hand):
        opening = self.gripper.opening(hand)
        ids = list(self.gripper.pad_box_indices)
        pads = hand.geom_position[:, ids], hand.geom_rotation[:, ids], hand.geom_half_size[ids]
        held, between = geo.pod_grasp(pod, rotation, pads, opening, self.grasp_radius)
        return held, opening, between

    def _endpoint(self, s, c, frames):
        pod, pod_R, fixture, fixture_R = self._actor_poses(s, c)
        slide = self.state.get(s, "slide_q").squeeze(-1)
        _, inside = geo.pod_regions(geo.housing_local(pod, fixture, fixture_R), slide)
        hand = self.gripper.from_flange(
            *IiwaKinematics.flange_from_frames(frames), self.state.get(s, "gripper_q")
        )
        held, opening, between = self._pod_grasp(pod, pod_R, hand)
        # Allow tilt during carry. Once seated, the extra 2 mm would count
        # an open hand as still holding for another release sample.
        held = held * (~inside.bool() | (opening <= geo.POD_WIDTH))
        return _Endpoint(
            pod, pod_R, fixture, fixture_R, slide, inside, held, opening, between, hand.collision_boxes()
        )

    def _updated(self, provisional, end, tcp_p):
        # Only a new imagined transition needs a push witness. Measured endpoints
        # already carry it and can be scored without re-testing the front panel.
        contact = geo.push_contact(
            tcp_p, end.fixture, end.fixture_rotation, end.slide, end.hand_boxes
        )
        updated = advance_process(
            self._process(provisional),
            slide=end.slide,
            pod_z=end.pod[..., 2],
            inside=end.inside,
            grasped=end.held,
            contact=contact,
        )
        columns = torch.stack(
            [updated[name].to(provisional.dtype) for name in geo.PROCESS_FIELDS], -1
        )
        return torch.cat((provisional[..., : self._process_start], columns), -1)

    def _final(self, s, end):
        velocity = self.state.get(s, "object_velocity")
        slide_v = self.state.get(s, "slide_dq").squeeze(-1)
        clear = geo.hand_clearance(
            end.hand_boxes,
            end.pod,
            end.pod_rotation,
            end.fixture,
            end.fixture_rotation,
            end.slide,
            margin=self.clearance_margin,
        )
        ordered = (self.state.get(s, "stage") == 3) & ~self.state.get(s, "failed").bool()
        return (
            ordered.squeeze(-1).to(s.dtype)
            * straight_through_gate(end.slide < native.CLOSED, native.CLOSED - end.slide, 0.002)
            * end.inside
            * (1 - end.held)
            * self._gate(self.rest_linear - velocity[:, :3].norm(dim=-1), 0.01)
            * self._gate(self.rest_angular - velocity[:, 3:].norm(dim=-1), 0.1)
            * self._gate(self.slide_rest - slide_v.abs(), 0.005)
            * straight_through_gate(clear > 0, clear, 0.001)
        )

    def _candidate(self, s, c):
        frames = IiwaKinematics.frames(self.state.get(s, "arm_q"))
        end = self._endpoint(s, c, frames)
        return self._final(s, end)

    def _count_success(self, provisional, candidate):
        count = self.state.get(provisional, "success_count")
        return torch.cat(
            (
                provisional[..., : self.state.slices["success_count"].start],
                candidate.unsqueeze(-1) * (count + 1),
                provisional[..., self._process_start :],
            ),
            -1,
        )

    def _transition(self, s, delta, a, c, new, tendon):
        provisional = self.integrate_command(s, delta, a, new, tendon)
        frames = IiwaKinematics.frames(self.state.get(provisional, "arm_q"))
        tcp = IiwaKinematics.tcp_from_frames(frames)
        end = self._endpoint(provisional, c, frames)
        updated = self._updated(provisional, end, tcp[0])
        return self._count_success(updated, self._final(updated, end)), end, frames, tcp

    def integrate(self, s, delta, a, c):
        _, new, tendon = self._command(s, self._applied_action(s, a, c))
        return self._transition(s, delta, a, c, new, tendon)[0]

    def imagine_endpoint(self, s, a, c, obs, delta, new, tendon):
        post, end, frames, tcp = self._transition(s, delta, a, c, new, tendon)
        shaped = self._shaping(s, self._applied_action(s, a, c), post, tcp, end)
        count = self.state.get(post, "success_count").squeeze(-1)
        reward, done = self._reward_from_count(s, a, post, shaped, count, frames)
        history = self._append_frame(obs, self._observe_at_tcp(post, c, tcp))
        return post, reward, done, history

    def _imagined_terms(self, s, a, s1, c, frames, tcp):
        # Captured endpoints already carry native process updates.
        end = self._endpoint(s1, c, frames)
        return self._final(s1, end), self._shaping(s, a, s1, tcp, end)

    def _task_reward(self, s, a, s1, c):
        frames = IiwaKinematics.frames(self.state.get(s1, "arm_q"))
        tcp = IiwaKinematics.tcp_from_frames(frames)
        return self._shaping(s, a, s1, tcp, self._endpoint(s1, c, frames))

    def _reach(self, distance):
        near = 1 - torch.tanh(distance / 0.10)
        far = 1 - torch.tanh(distance / self.far_reaching_scale)
        return 0.5 * (near + far)

    def _shaping(self, s, a, s1, tcp, end):
        stage = self.state.get(s1, "stage").squeeze(-1)
        tcp_p, tcp_R = tcp
        grasp, grasp_R = geo.drawer_grasp_pose(end.pod, end.fixture_rotation)
        target, lift, angle = _pick_waypoint(tcp_p, tcp_R, grasp, grasp_R)
        # Include the remaining descent at both moving waypoints. Otherwise
        # drifting sideways raises the waypoint towards the hand and earns credit.
        distances = torch.stack(((tcp_p - target).norm(dim=-1) + lift, 0.15 * angle), -1)
        grasp_reach = self._reach(distances).mean(-1)
        opened = self._gate(end.opening - geo.HELD_BAND[1], 0.002).detach()
        closing = ((tcp_p - grasp).norm(dim=-1) < _CLOSE_DISTANCE) & end.between
        ready = 0.25 + 0.75 * torch.where(closing, 1.0, opened)
        seen = self.state.get(s1, "confirmed").squeeze(-1).bool() | (stage >= 1)
        held = end.held.detach()
        grasp_stage_reach = torch.where(seen, 1.0, held + (1 - held) * grasp_reach * ready)
        reach = torch.where(stage < 2, grasp_stage_reach, 1 + _panel_reach(tcp_p, end, stage))

        goal = geo.drawer_goal(end.fixture, end.fixture_rotation, end.slide)
        progress = geo.stage_progress(
            stage, end.pod[:, 2], self.state.get(s1, "pod_z0").squeeze(-1), end.pod, goal, end.slide
        )
        # A displaced pod can rise before either pad has touched it. Give
        # credit for lifting through the grasp proxy, without waiting for
        # six consecutive samples or changing the native confirmation rule.
        progress = torch.where(~seen, end.held * progress, progress)
        # In a held descent the model tracks the TCP much better than the pod.
        # Share the placement credit, keeping the expert hover height during carry.
        lateral = (tcp_p[:, :2] - goal[:, :2]).norm(dim=-1)
        hover = 0.06 * (1 - torch.exp(-(lateral / 0.04).square()))
        dz = tcp_p[:, 2] - goal[:, 2] - native.GRASP_Z - hover
        hand_distance = torch.stack((lateral, dz), -1).norm(dim=-1) + hover
        hand_progress = (-10 * hand_distance).exp()
        progress = stage + torch.where(stage == 1, 0.5 * (progress + hand_progress), progress)
        alive = ~self.state.get(s1, "failed").squeeze(-1).bool()

        # Credit the endpoint as soon as the pod seats, and keep it through the push.
        placed_pod = torch.where(stage >= 2, 1.0, (stage == 1) * end.inside)

        # Command costs depend on the PRE-step grasp and landing geometry: a model
        # that drops the pod on an open command cannot erase the cost of that action.
        with torch.no_grad():
            pre_pod = self.state.get(s, "object_position")
            pre_rotation = six_to_matrix(self.state.get(s, "object_rotation"))
            frames = IiwaKinematics.frames(self.state.get(s, "arm_q"))
            pre_hand = self.gripper.from_flange(
                *IiwaKinematics.flange_from_frames(frames), self.state.get(s, "gripper_q")
            )
            pre_held, _, pre_between = self._pod_grasp(pre_pod, pre_rotation, pre_hand)
            _, seated = geo.pod_regions(
                geo.housing_local(pre_pod, end.fixture, end.fixture_rotation),
                self.state.get(s, "slide_q").squeeze(-1),
            )
            previous = self.state.get(s, "stage").squeeze(-1)
            was_alive = ~self.state.get(s, "failed").squeeze(-1).bool()
            outside = pre_held * was_alive * ((previous == 0) | ((previous == 1) & ~seated.bool()))
            inside = was_alive * (previous == 1) * seated
            pre_tcp, pre_R = IiwaKinematics.tcp_from_frames(frames)
            pre_grasp, pre_grasp_R = geo.drawer_grasp_pose(pre_pod, end.fixture_rotation)
            pre_distance = (pre_tcp - pre_grasp).norm(dim=-1)
            aligned = pre_between & (pre_distance < _CLOSE_DISTANCE)
            empty = was_alive & (previous == 0) & (pre_held == 0)
            approach = empty & (pre_distance > 0.04)
            waypoint, _, _ = _pick_waypoint(pre_tcp, pre_R, pre_grasp, pre_grasp_R)
            aim = torch.where(aligned[:, None], pre_grasp, waypoint)
            offset = (pre_tcp - aim) / self.cfg.position_scale
            withdrawing = was_alive & (previous == 2) & (pre_distance < 0.04)

            # The predicted endpoint can miss the first contact spike. Charge
            # continued motion into an already loaded spring, leaving retreat free.
            load = spring_load(
                self.state.get(s, "arm_q"), self.state.get(s, "q_des"), self.state.get(s, "qdot_des")
            ).amax(-1)
            pressure = ((load - 0.6) / 0.4).clamp(0, 1)
            lag = self.state.get(s, "setpoint_position") - pre_tcp
            direction = torch.nn.functional.normalize(lag, dim=-1)

        # Split empty-hand reach equally between approach and closing. Use the
        # same alignment as readiness, before the command can move the pod.
        # Each pad travels half the remaining gap. Stop at the loaded band so
        # squeezing through the pod cannot increase the credit.
        # On first predicted contact the hold cost is not active yet.
        # Keep scoring the close command until that cost takes over.
        acquiring = ~seen & (pre_held == 0)
        command_open = self._commands_open(a)
        pad_travel = 0.5 * (end.opening - geo.HELD_BAND[1]).relu()
        grip_credit = 0.5 + 0.5 * aligned * (1 - command_open) * self._reach(pad_travel)
        reach = torch.where(acquiring, reach * grip_credit, reach)

        # Score the requested displacement against the same fixed target
        # before and after the command. Once aligned, retreat and overshoot
        # both lose credit, even before the impedance controller responds.
        step = a[:, :3].clamp(-1, 1)
        # Never trade extra spring pressure for a closer command target.
        advance = (pressure == 0) * (offset.norm(dim=-1) - (offset + step).norm(dim=-1))
        into_load = (direction * step).sum(-1).relu()
        # Pay opening beyond the loaded band, with a derivative from the first
        # decompression of the pads. Later stages retain the completed release credit.
        low, high = geo.HELD_BAND[0], geo.POD_WIDTH
        opening = end.opening
        fraction = ((opening - high) / 0.002).clamp(0, 1)
        release_end = high + 0.002
        soft = torch.where(opening < release_end, (opening - low).clamp_min(0) / (release_end - low), 1.0)
        release = torch.where(stage >= 2, 1.0, inside * (fraction.detach() + (soft - soft.detach())))
        return POLICY_DT * (
            0.2 * ((reach + progress + release) * alive)
            + 0.25 * placed_pod * alive
            - self.outside_release_penalty * outside * command_open
            - self.inside_hold_cost * (inside + withdrawing) * self._commands_closed(a)
            - 0.2 * approach * self._commands_closed(a)
            + 0.2 * empty * (advance.clamp(-1, 1) - aligned * command_open)
            - 0.5 * pressure * into_load.square()
        )

    def action_bound_cost(self, a):
        return (self.action_bound_weight / 0.05) * super().action_bound_cost(a)

    def contract(self):
        return {
            **super().contract(),
            "outside_release_penalty": self.outside_release_penalty,
            "inside_hold_cost": self.inside_hold_cost,
            "action_bound_weight": self.action_bound_weight,
            "grasp_radius": self.grasp_radius,
            "far_reaching_scale": self.far_reaching_scale,
            "clearance_margin": self.clearance_margin,
            "rest_linear": self.rest_linear,
            "rest_angular": self.rest_angular,
            "slide_rest": self.slide_rest,
        }
