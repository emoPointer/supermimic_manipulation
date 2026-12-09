"""Small per-episode dynamics randomization of the Gaussian target domain (eval protocol eval100-v2).

The sim source domain keeps the nominal dynamics for data and evaluation (eval100-v2 there is eval100); the
Gaussian target domain keeps them for its data, and only its evaluation episodes get these perturbations on top of
the visual jitter (eval_jitter), so that the target gap is visual + dynamics. Causes only, never phenomena: no table
height, TCP offset, action noise, camera latency or proprioception noise.

Each episode's parameters are a pure function of its seed (a numpy stream of their own, apart from the layout,
the expert's plan and the visual jitter), so every method meets the same perturbations, and they are set per world
(mujoco_warp model fields expanded to num_envs; every field used here is per world in mujoco_warp 3.10):

- objects (every movable body of the task's entities): mass x U[0.9, 1.1] with the inertia scaled by the same factor
  (uniform density), centre of mass shifted U[-2, 2] mm per body axis;
- contact friction: MuJoCo uses the higher-priority geom's friction, else the element-wise max. Every non-robot geom
  (task entities, table, fixtures; all 1.0 / 0.005 / 0.0001, priority 0) is scaled by one surface factor
  U[0.9, 1.1], so object-table, object-fixture and object-object contacts scale exactly by it; the finger pads
  (priority 1, 0.6 / 0.7) by one finger factor U[0.9, 1.1], so object-pad contacts scale exactly by that. Each
  factor scales the whole (sliding, torsional, rolling) triple; torsional and rolling are inert here (condim 3);
- arm links 1-7: mass and inertia x U[0.95, 1.05] per link. The cabinet's gravity compensation (MuJoCo gravcomp on
  links 1-7, the plant's stand-in for Sunrise's model) stays NOMINAL: body_gravcomp = 1 / factor, so the
  compensating force (gravcomp x mass x g at the unchanged centre of mass) equals the nominal one;
- end payload: U[-0.1, 0.1] kg added at the gripper base's centre of mass (a point mass; the tool's weight is left
  to the controller, which compensates the NOMINAL tool mass);
- arm joints: damping, frictionloss and armature x U[0.9, 1.1] per joint;
- gripper: actuator gain x U[0.9, 1.1] (kp in gainprm[0] and -biasprm[1], and the force limit, which bounds the
  grip force when the fingers close on a part); damping of every gripper joint x one U[0.9, 1.1];
- control latency: 0 or 1 policy step (50 ms), fixed for the episode: the commanded action is applied one step
  late (the evaluation loop holds it back; the first step of a delayed episode applies the reset pose).

The controller keeps the nominal model by construction: the impedance controller (clab.control.impedance) uses
its own analytic serial chain (dynamics.json control_links, nominal tool mass), and the cabinet's joint damping is
fixed at reset from the host env.sim.mj_model, which these per-world GPU fields never touch.

After writing the fields, mujoco_warp.set_const recomputes the mass-dependent constants (subtree masses, inverse
weights, actuator_acc0) per world; the constants it also writes that are not expanded per world (stat.meaninertia,
eq_data, camera and light references, tendon_lengthspring) are restored to their compiled values, so no world
depends on another's parameters.

Owns `EvalDynamicsCfg`, `sample` (the stream `DYNAMICS_STREAM` of an episode seed), `movable_bodies` and
`EvalDynamics` (expands the model fields per world, applies samples, keeps the nominal controller model). Which
protocol and domain get it is eval.protocol.protocol_dynamics.

    from clab.eval.dynamics import EvalDynamics, EvalDynamicsCfg
    dynamics = EvalDynamics(env, EvalDynamicsCfg())
    dynamics.apply([dynamics.sample(seed) for seed in episode_seeds]); env.sim.forward()
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import mujoco
import numpy as np
import torch
import warp as wp

from clab.cell import names as D

DYNAMICS_STREAM = 0x45564432  # "EVD2": the dynamics' numpy stream of an episode seed
NOT_OBJECTS = ("robot", "fixtures", "camera_anchor")
ROBOT = "robot/"
# set_const writes these too; not expanded per world, so they would take world 0's values: restored after
UNEXPANDED_CONSTANTS = ("eq_data", "cam_pos0", "cam_poscom0", "cam_mat0", "light_pos0", "light_poscom0", "light_dir0",
                        "tendon_lengthspring")
# what set_const derives from mass, inertia and armature (mjlab's _DERIVED_FIELDS of RecomputeLevel.set_const)
DERIVED = ("body_subtreemass", "dof_invweight0", "body_invweight0", "tendon_length0", "tendon_invweight0",
           "actuator_acc0")
FIELDS = ("body_mass", "body_inertia", "body_ipos", "body_gravcomp", "geom_friction", "dof_damping",
          "dof_frictionloss", "dof_armature", "actuator_gainprm", "actuator_biasprm", "actuator_forcerange")


@dataclass(frozen=True, kw_only=True)
class EvalDynamicsCfg:
    """Half-widths of the uniform factors (1 +- this) and offsets."""

    object_mass: float = 0.10  # inertia scaled by the same factor
    object_com: float = 0.002  # [m] per body axis
    surface_friction: float = 0.10  # every non-robot geom
    finger_friction: float = 0.10  # the finger pads
    link_mass: float = 0.05  # arm links 1-7, mass and inertia; gravity compensation stays nominal
    payload: float = 0.10  # [kg] added at the gripper base's centre of mass
    joint_damping: float = 0.10
    joint_frictionloss: float = 0.10
    joint_armature: float = 0.10
    grip_gain: float = 0.10  # gripper actuator kp and force limit
    gripper_damping: float = 0.10  # every gripper joint, one factor
    latency_steps: tuple = (0, 1)  # policy steps, one of them per episode


def sample(cfg: EvalDynamicsCfg, episode_seed: int, objects: tuple[str, ...]) -> dict:
    """One episode's parameters from its seed alone; `objects` are the movable body names (sorted). JSON-ready.
    The draw order is fixed: robot and contact terms first, then one (mass, com) per object in name order."""
    rng = np.random.default_rng([int(episode_seed), DYNAMICS_STREAM])

    def factor(half, n=None):
        x = rng.uniform(1 - half, 1 + half, n)
        return float(x) if n is None else x.tolist()

    out = dict(seed=int(episode_seed))
    out["surface_friction"] = factor(cfg.surface_friction)
    out["finger_friction"] = factor(cfg.finger_friction)
    out["latency_steps"] = int(cfg.latency_steps[int(rng.integers(len(cfg.latency_steps)))])
    out["payload_kg"] = float(rng.uniform(-cfg.payload, cfg.payload))
    out["grip_gain"] = factor(cfg.grip_gain)
    out["gripper_damping"] = factor(cfg.gripper_damping)
    out["link_mass"] = factor(cfg.link_mass, 7)
    out["joint_damping"] = factor(cfg.joint_damping, 7)
    out["joint_frictionloss"] = factor(cfg.joint_frictionloss, 7)
    out["joint_armature"] = factor(cfg.joint_armature, 7)
    out["objects"] = {name: dict(mass=factor(cfg.object_mass),
                                 com=rng.uniform(-cfg.object_com, cfg.object_com, 3).tolist())
                      for name in sorted(objects)}
    return out


def movable_bodies(m: mujoco.MjModel) -> tuple[str, ...]:
    """Task-entity bodies that move (not welded to the world) and have mass."""
    names = []
    for b in range(1, m.nbody):
        name = m.body(b).name
        if name.split("/")[0] in NOT_OBJECTS or m.body_weldid[b] == 0 or m.body_mass[b] <= 0:
            continue
        names.append(name)
    return tuple(sorted(names))


class EvalDynamics:
    """Applies samples to all worlds of a make_env(..., controller="imp") env at once (any domain, cameras
    optional). Call apply() after env.reset() and before the next env.sim.forward()."""

    def __init__(self, env, cfg: EvalDynamicsCfg):
        self.env, self.cfg = env, cfg
        m = env.sim.mj_model
        self.objects = movable_bodies(m)
        self.object_ids = [m.body(n).id for n in self.objects]
        self.links = [m.body(f"{ROBOT}iiwa_link_{k}").id for k in range(1, 8)]
        if not all(m.body_gravcomp[b] == 1.0 for b in self.links):
            raise ValueError("arm links 1-7 are expected to be gravity compensated (gravcomp 1)")
        self.payload = m.body(ROBOT + D.GRIPPER_BASE).id
        if m.body_gravcomp[self.payload] != 0.0:
            raise ValueError("the gripper base is expected to carry no gravity compensation")
        self.arm_dofs = [int(m.jnt_dofadr[m.joint(ROBOT + j).id]) for j in D.ARM_JOINTS]
        self.gripper_dofs = [int(m.jnt_dofadr[j]) for j in range(m.njnt)
                             if m.joint(j).name.startswith(ROBOT + D.GRIPPER_PREFIX)]
        self.grip = m.actuator(ROBOT + D.GRIPPER_ACTUATOR).id
        collide = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        robot = np.array([m.body(int(b)).name.startswith(ROBOT) for b in m.geom_bodyid])
        self.pads = np.flatnonzero(collide & robot & (m.geom_priority > 0)).tolist()
        self.surfaces = np.flatnonzero(collide & ~robot).tolist()
        if not self.pads or np.any(m.geom_priority[self.surfaces] >= m.geom_priority[self.pads].min()):
            raise ValueError("expected finger pads that out-prioritize every non-robot geom")
        env.sim.expand_model_fields(FIELDS + DERIVED)
        self.default = {f: env.sim.get_default_field(f).clone() for f in FIELDS}
        n, dev = env.num_envs, env.device
        self.latency = torch.zeros(n, dtype=torch.bool, device=dev)
        self.params: list[dict | None] = [None] * n

    def sample(self, episode_seed: int) -> dict:
        return sample(self.cfg, episode_seed, self.objects)

    def apply(self, params: list[dict]) -> None:
        """Set every world's parameters (one sample per world, in world order) and recompute the constants."""
        env, n = self.env, self.env.num_envs
        if len(params) != n:
            raise ValueError(f"need one sample per world ({n}), got {len(params)}")
        d ={f: v.unsqueeze(0).repeat(n, *([1] * v.ndim)) for f, v in self.default.items()}

        def t(x, like):
            return torch.as_tensor(np.asarray(x), device=like.device, dtype=like.dtype)

        for w, p in enumerate(params):
            for name, b in zip(self.objects, self.object_ids, strict=True):
                o = p["objects"][name]
                d["body_mass"][w, b] *= o["mass"]
                d["body_inertia"][w, b] *= o["mass"]
                d["body_ipos"][w, b] += t(o["com"], d["body_ipos"])
            scale = t(p["link_mass"], d["body_mass"])
            d["body_mass"][w, self.links] *= scale
            d["body_inertia"][w, self.links] *= scale[:, None]
            d["body_gravcomp"][w, self.links] = 1.0 / scale  # the cabinet compensates the nominal weight
            d["body_mass"][w, self.payload] += p["payload_kg"]
            d["geom_friction"][w, self.surfaces] *= p["surface_friction"]
            d["geom_friction"][w, self.pads] *= p["finger_friction"]
            for field, key in (("dof_damping", "joint_damping"), ("dof_frictionloss", "joint_frictionloss"),
                               ("dof_armature", "joint_armature")):
                d[field][w, self.arm_dofs] *= t(p[key], d[field])
            d["dof_damping"][w, self.gripper_dofs] *= p["gripper_damping"]
            a, g = self.grip, p["grip_gain"]
            d["actuator_gainprm"][w, a, 0] *= g
            d["actuator_biasprm"][w, a, 1] *= g
            d["actuator_forcerange"][w, a] *= g
            self.params[w] = p
        model = env.sim.model
        # mjlab writes model fields on warp's stream; these values were made on torch's current stream
        torch.cuda.synchronize(env.device)
        for f, v in d.items():
            getattr(model, f)[:] = v
        torch.cuda.synchronize(env.device)
        self.latency[:] = torch.tensor([p["latency_steps"] > 0 for p in params], device=env.device)
        self._set_const()

    def _set_const(self) -> None:
        sim = self.env.sim
        m = sim.wp_model
        saved = {name: wp.clone(getattr(m, name)) for name in UNEXPANDED_CONSTANTS if getattr(m, name).size}
        meaninertia = wp.clone(m.stat.meaninertia)
        biasprm = sim.model.actuator_biasprm[:].clone()
        torch.cuda.synchronize(self.env.device)
        import mujoco_warp as mjwarp

        with wp.ScopedDevice(sim.wp_device):
            mjwarp.set_const(m, sim.wp_data)
            for name, value in saved.items():
                wp.copy(getattr(m, name), value)
            wp.copy(m.stat.meaninertia, meaninertia)
            wp.synchronize_device(sim.wp_device)
        if not torch.equal(sim.model.actuator_biasprm[:], biasprm):  # dampratio resolution: not expected here
            raise RuntimeError("set_const changed actuator_biasprm")

    def metadata(self) -> dict:
        m = self.env.sim.mj_model
        return dict(config=asdict(self.cfg), stream=DYNAMICS_STREAM, objects=list(self.objects),
                    surface_geoms=len(self.surfaces), pad_geoms=[m.geom(g).name for g in self.pads],
                    gripper_dofs=len(self.gripper_dofs),
                    controller="nominal: analytic control_links + nominal tool mass; cabinet damping from the host "
                               "mj_model; plant gravcomp kept at the nominal weight")
