"""Startup dynamics of the KUKA training cell, sampled once per parallel world.

Use `randomize_dynamics` as a startup event. EVD2 owns the per-seed sampling and
body/geom selection. Inertials use SI units, CoM offsets are in each body's frame.
"""

from dataclasses import fields

import mujoco_warp as mjwarp
import torch
import warp as wp

from clab.eval.dynamics import FIELDS, UNEXPANDED_CONSTANTS, EvalDynamics, EvalDynamicsCfg


def training_ranges() -> EvalDynamicsCfg:
    """Use 1.5 times the EVD2 half-widths with zero action latency."""
    reference = EvalDynamicsCfg()
    widths = {
        f.name: 1.5 * getattr(reference, f.name)
        for f in fields(reference)
        if f.name != "latency_steps"
    }
    return EvalDynamicsCfg(**widths, latency_steps=(0,))


def randomize_dynamics(env, env_ids, seed):
    """Write the sampled fields in one batched operation per physical quantity."""
    del env_ids  # Startup initializes the entire batch.
    dynamics = EvalDynamics(env, training_ranges())
    samples = [dynamics.sample(seed + i) for i in range(env.num_envs)]
    # Tensor views keep writes on the same stream as the sampled factors.
    target = {name: getattr(env.sim.model, name)[:] for name in FIELDS}

    def column(key):
        return torch.as_tensor([p[key] for p in samples], dtype=torch.float32, device=env.device)

    def scale(field, indices, factors):
        nominal = dynamics.default[field][indices]
        target[field][:, indices] = nominal * factors

    for name, body in zip(dynamics.objects, dynamics.object_ids, strict=True):
        masses = [p["objects"][name]["mass"] for p in samples]
        offsets = [p["objects"][name]["com"] for p in samples]
        mass = torch.tensor(masses, device=env.device)
        scale("body_mass", body, mass)
        scale("body_inertia", body, mass[:, None])
        target["body_ipos"][:, body] = dynamics.default["body_ipos"][body] + torch.tensor(
            offsets, device=env.device
        )

    mass = column("link_mass")
    scale("body_mass", dynamics.links, mass)
    scale("body_inertia", dynamics.links, mass[..., None])
    target["body_gravcomp"][:, dynamics.links] = 1.0 / mass
    target["body_mass"][:, dynamics.payload] = dynamics.default["body_mass"][
        dynamics.payload
    ] + column("payload_kg")
    scale("geom_friction", dynamics.surfaces, column("surface_friction")[:, None, None])
    scale("geom_friction", dynamics.pads, column("finger_friction")[:, None, None])
    for field, key in (
        ("dof_damping", "joint_damping"),
        ("dof_frictionloss", "joint_frictionloss"),
        ("dof_armature", "joint_armature"),
    ):
        scale(field, dynamics.arm_dofs, column(key))
    scale("dof_damping", dynamics.gripper_dofs, column("gripper_damping")[:, None])
    g = column("grip_gain")
    a = dynamics.grip
    target["actuator_gainprm"][:, a, 0] = dynamics.default["actuator_gainprm"][a, 0] * g
    target["actuator_biasprm"][:, a, 1] = dynamics.default["actuator_biasprm"][a, 1] * g
    scale("actuator_forcerange", a, g[:, None])

    # EVD2 preserves the shared constants that set_const writes from world zero.
    sim = env.sim
    m = sim.wp_model
    if sim.wp_device.is_cuda:
        torch.cuda.synchronize(env.device)
    with wp.ScopedDevice(sim.wp_device):
        saved = {
            name: wp.clone(getattr(m, name))
            for name in UNEXPANDED_CONSTANTS
            if getattr(m, name).size
        }
        meaninertia = wp.clone(m.stat.meaninertia)
        mjwarp.set_const(m, sim.wp_data)
        for name, value in saved.items():
            wp.copy(getattr(m, name), value)
        wp.copy(m.stat.meaninertia, meaninertia)
        wp.synchronize_device(sim.wp_device)
