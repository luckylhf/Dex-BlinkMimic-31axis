"""Simulator domain randomization and the layout of the sim context xi.

Every randomized simulator parameter is part of xi, which the world model and critic see (the
policy does not). The defaults are the paper's G1 setup: friction once per env, joint (encoder)
offsets per episode, and a CoM offset of ``RobotSpec.com_body`` once per env. A robot can switch on
more terms in ``RobotSpec.dr``; each is applied with the corresponding mjlab ``dr`` function where
mjlab has one, and its values are read back from the model into xi.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import mujoco
import torch

from .control import TARGET_DELAY_GROUPS

if TYPE_CHECKING:
    from .robot import RobotSpec


@dataclass(frozen=True)
class DomainRandCfg:
    friction_range: tuple[float, float] = (0.3, 1.2)
    """Contact friction, sampled once per env."""
    friction_geoms: str | None = None
    """Regex of the robot geoms that get it (None: every robot geom). Robot geoms win over the
    ground either by MuJoCo's max-of-pair rule (ground at the bottom of the range) or by priority."""
    joint_offset: dict[str, float] = field(default_factory=lambda: {".*": 0.01})
    """Joint regex -> half-range (rad) of the encoder offset, per episode: the policy reads q + bias and
    the PD target moves by -bias, as on a robot whose encoder zero is off."""
    com_mass_range: tuple[float, float] | None = None
    """None: ``com_body`` CoM offset once per env. Otherwise ``com_body`` is randomized per episode by
    pseudo-inertia: mass scale in this range and CoM shift in ``RobotSpec.com_range``."""
    link_mass_range: tuple[float, float] | None = None
    """Per-link mass scale (inertia scaled with it, pseudo-inertia), per episode."""
    link_mass_exclude: tuple[str, ...] = ()
    """Bodies kept out of the link-mass term (``com_body`` always is)."""
    solref_geoms: str | None = None
    solref_timeconst: tuple[float, float] = (0.02, 0.02)
    solref_dampratio: tuple[float, float] = (1.0, 1.0)
    """Contact solref of ``solref_geoms`` (shared across them), per episode."""
    pd_gain_scale: tuple[tuple[tuple[int, ...], tuple[float, float], tuple[float, float]], ...] = ()
    """(actuator ids, kp scale range, kd scale range), per joint and episode."""
    armature_range: tuple[float, float] | None = None
    """Independent relative scale of each joint's nominal armature."""
    damping_range: tuple[float, float] | None = None
    """Per-joint scale of passive joint damping, per episode."""
    push_interval_s: tuple[float, float] | None = None
    push_velocity: tuple[float, ...] = (0.0,) * 6
    """Root velocity kick (x, y, z, roll, pitch, yaw half-ranges) every push_interval_s."""
    reset_pos: tuple[float, float, float] = (0.05, 0.05, 0.01)
    reset_rot: tuple[float, float, float] = (0.1, 0.1, 0.2)
    reset_lin_vel: tuple[float, float, float] = (0.5, 0.5, 0.2)
    reset_ang_vel: tuple[float, float, float] = (0.52, 0.52, 0.78)
    reset_joint_pos: float = 0.1
    reset_joint_vel: float = 0.0
    """Half-ranges of the offsets from the reference state at episode start."""
    armature_at_startup: bool = False
    """Sample armature once per environment when true, otherwise per episode."""
    nominal_sliding_friction: float = 1.0
    """Sliding friction used in nominal evaluation and deployment."""
    ground_geom: str | None = None
    """Compiled terrain geometry name. None selects geometries on the world body."""
    contact_softness_geoms: tuple[str, ...] = ()
    contact_softness_range: tuple[float, float] | None = None
    """Foot time constants in seconds, from nominal to soft. One startup sample per world."""
    joint_friction_range: tuple[float, float] | None = None
    """Absolute coupled Coulomb and linear viscous friction range, per joint and world."""
    mass_segment_range: tuple[float, float] | None = None
    """Relative mass and inertia range, shared by each moving body and its welded descendants."""
    target_delay_steps: int = 0
    """Maximum physics steps of target delay per group. Zero disables the delay context."""
    training_dr_curriculum: tuple[int, int, int] | None = None
    """Early start, late start and ramp length in training iterations."""
    kp_scale_range: tuple[float, float] | None = None
    kd_scale_range: tuple[float, float] | None = None
    """Independent proportional and derivative gain scales, per joint and episode."""


def _match(patterns: dict[str, float], names, default: float = 0.0) -> list[float]:
    out = []
    for n in names:
        val = default
        for pat, v in patterns.items():
            if re.fullmatch(pat, n):
                val = v
        out.append(val)
    return out


def _position_drive_ids(model, indexing, joint_names, device):
    """Map compiled direct position drives to the policy's joint order."""
    joints = {joint.name.rsplit("/", 1)[-1]: joint.id for joint in indexing.joints}
    drives: dict[int, list[int]] = {}
    for actuator in indexing.actuators or ():
        aid = actuator.id
        if model.actuator_trntype[aid] == mujoco.mjtTrn.mjTRN_JOINT:
            drives.setdefault(int(model.actuator_trnid[aid, 0]), []).append(aid)
    ids = []
    for name in joint_names:
        matching = drives.get(joints[name], [])
        if len(matching) != 1:
            raise ValueError(f"Expected one direct position actuator for joint {name}")
        aid = matching[0]
        kp = model.actuator_gainprm[aid, 0]
        bias = model.actuator_biasprm[aid]
        if (model.actuator_dyntype[aid] != mujoco.mjtDyn.mjDYN_NONE
                or model.actuator_gaintype[aid] != mujoco.mjtGain.mjGAIN_FIXED
                or model.actuator_biastype[aid] != mujoco.mjtBias.mjBIAS_AFFINE
                or not (math.isfinite(kp) and kp > 0 and math.isclose(bias[1], -kp)
                        and math.isfinite(bias[2]) and bias[2] <= 0 and bias[0] == 0)):
            raise ValueError(f"Expected a compiled position PD drive for joint {name}")
        ids.append(aid)
    return torch.tensor(ids, device=device)


class XiLayout:
    """Slices of xi and its normalization (center, half-range) for the networks."""

    def __init__(self, robot: RobotSpec, device: str):
        c, s = robot.dr, robot.sensing
        J = robot.num_joints
        self.slices: dict[str, slice] = {}
        centers, scales, fixed = [], [], []

        def add(name: str, center: list[float], scale: list[float], *, physical_scale: bool = False):
            n = sum(sl.stop - sl.start for sl in self.slices.values())
            self.slices[name] = slice(n, n + len(center))
            centers.extend(center), scales.extend(scale)
            fixed.extend([physical_scale] * len(center))

        lo, hi = c.friction_range
        add("friction", [(lo + hi) / 2], [(hi - lo) / 2])
        add("joint_offset", [0.0] * J, [max(h, 1e-6) for h in _match(c.joint_offset, robot.joint_names)])
        add("com", [0.0] * 3, [0.05] * 3)  # fixed scale (the paper setup's normalization)
        if c.com_mass_range is not None:
            add("com_mass", [sum(c.com_mass_range) / 2], [(c.com_mass_range[1] - c.com_mass_range[0]) / 2])
        self.link_bodies: list[str] = []
        if c.link_mass_range is not None:
            m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
            excl = (robot.com_body, *c.link_mass_exclude)
            self.link_bodies = [m.body(b).name for b in range(1, m.nbody)
                                if not any(re.fullmatch(p, m.body(b).name) for p in excl)]  # fmt: skip
            add("link_mass", [sum(c.link_mass_range) / 2] * len(self.link_bodies),
                [(c.link_mass_range[1] - c.link_mass_range[0]) / 2] * len(self.link_bodies))  # fmt: skip
        if c.solref_geoms is not None:
            add("solref", [sum(c.solref_timeconst) / 2, sum(c.solref_dampratio) / 2],
                [max((c.solref_timeconst[1] - c.solref_timeconst[0]) / 2, 1e-6),
                 max((c.solref_dampratio[1] - c.solref_dampratio[0]) / 2, 1e-6)])  # fmt: skip
        if (c.kp_scale_range is None) != (c.kd_scale_range is None):
            raise ValueError("Scheduled PD randomization requires both Kp and Kd scale ranges")
        if c.kp_scale_range is not None:
            if c.pd_gain_scale:
                raise ValueError("Scheduled PD randomization cannot overlap per-episode mjlab PD events")
            for name, (lo, hi) in (("kp", c.kp_scale_range), ("kd", c.kd_scale_range)):
                add(name, [1.0] * J, [max(abs(lo - 1.0), abs(hi - 1.0))] * J, physical_scale=True)
        elif c.pd_gain_scale:
            add("kp", [1.0] * J, [0.2] * J)
            add("kd", [1.0] * J, [0.5] * J)
        if c.armature_range is not None:
            add("armature", [sum(c.armature_range) / 2] * J, [(c.armature_range[1] - c.armature_range[0]) / 2] * J)
        if c.damping_range is not None:
            add("damping", [sum(c.damping_range) / 2] * J, [(c.damping_range[1] - c.damping_range[0]) / 2] * J)
        if c.joint_friction_range is not None:
            lo, hi = c.joint_friction_range
            add("joint_friction", [(lo + hi) / 2] * J, [(hi - lo) / 2] * J, physical_scale=True)
        self.mass_segment_names: tuple[str, ...] = ()
        self.mass_segment_by_body: dict[str, int] = {}
        if c.mass_segment_range is not None:
            # Body order is parent-first. A body without joints inherits its parent's segment.
            model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
            segment_names = []
            for body_id in range(1, model.nbody):
                name = model.body(body_id).name
                parent_id = int(model.body_parentid[body_id])
                if parent_id == 0 or model.body_jntnum[body_id] > 0:
                    segment = len(segment_names)
                    segment_names.append(name)
                else:
                    segment = self.mass_segment_by_body[model.body(parent_id).name]
                self.mass_segment_by_body[name] = segment
            self.mass_segment_names = tuple(segment_names)
            lo, hi = c.mass_segment_range
            add("mass_segment", [1.0] * len(segment_names), [max(abs(lo - 1.0), abs(hi - 1.0))] * len(segment_names),
                physical_scale=True)
        if c.target_delay_steps > 0:
            add("delay", [0.] * len(TARGET_DELAY_GROUPS), [float(c.target_delay_steps)] * len(TARGET_DELAY_GROUPS),
                physical_scale=True)
        if s.imu is not None:
            add("imu_tilt", [0.0, 0.0], [max(s.imu.tilt, 1e-6)] * 2)
            add("gyro_bias", [0.0] * 3, [max(s.imu.gyro_bias, 1e-6)] * 3)
        if s.joint_vel_filter is not None:
            lo, hi = s.joint_vel_filter.tau_scale_range
            add("qd_tau_scale", [(lo + hi) / 2], [max((hi - lo) / 2, 1e-6)])
        if c.contact_softness_range is not None:
            nominal, softest = c.contact_softness_range
            add("contact_softness", [nominal], [softest - nominal], physical_scale=True)
        self.dim = len(centers)
        self.center = torch.tensor(centers, device=device)
        self.scale = torch.tensor(scales, device=device)
        self.fixed_normalization = torch.tensor(fixed, dtype=torch.bool, device=device)

    def normalize(self, xi: torch.Tensor) -> torch.Tensor:
        return (xi - self.center) / self.scale

    def get(self, xi: torch.Tensor, name: str) -> torch.Tensor:
        return xi[..., self.slices[name]]


class DomainRandomizer:
    """Samples and applies the per-env simulator parameters of ``robot.dr`` and writes them into xi.

    ``env`` is the :class:`blinkmimic.env.TrackingSim` (it carries ``scene``, ``sim``, ``num_envs`` and
    ``device``, which mjlab's ``dr`` functions use).
    """

    def __init__(self, robot: RobotSpec, layout: XiLayout, env, eval_mode: bool):
        from mjlab.envs.mdp import dr
        from mjlab.managers.event_manager import RecomputeLevel
        from mjlab.managers.scene_entity_config import SceneEntityCfg

        self.no_recompute = RecomputeLevel.none
        self.cfg, self.spec, self.layout, self.env = robot.dr, robot, layout, env
        self.eval_mode = eval_mode
        c, sim, ent = self.cfg, env.sim, env.robot
        dev = env.device
        self.J = robot.num_joints
        self.com_body_id = ent.indexing.body_ids[ent.find_bodies(robot.com_body)[0][0]]
        self.joint_offset_half = torch.tensor(_match(c.joint_offset, robot.joint_names), device=dev)
        geom_names = ent.geom_names
        self.friction_geoms = (ent.indexing.geom_ids if c.friction_geoms is None else
                               ent.indexing.geom_ids[[i for i, n in enumerate(geom_names) if re.fullmatch(c.friction_geoms, n)]])  # fmt: skip
        if c.ground_geom is None:
            self.ground_geoms = torch.nonzero(torch.as_tensor(sim.mj_model.geom_bodyid == 0, device=dev)).flatten()
        else:
            self.ground_geoms = torch.tensor([sim.mj_model.geom(c.ground_geom).id], device=dev)
        if c.solref_geoms is not None:
            self.solref_geoms = ent.indexing.geom_ids[[i for i, n in enumerate(geom_names) if re.fullmatch(c.solref_geoms, n)]]
        self.dof_ids = ent.indexing.joint_v_adr

        # mjlab dr terms used per episode, with their resolved entity configs
        self._terms: list[tuple] = []
        self._startup_armature = None
        self._joint_friction_sample = self._mass_sample = None
        self._contact_timeconst_sample = None
        self._dynamics_scale = 0.0
        self._pd_ids = None
        if c.com_mass_range is not None:
            (t1, t2, t3) = robot.com_range
            cfg = SceneEntityCfg("robot", body_names=(robot.com_body,))
            alpha = (math.log(c.com_mass_range[0]) / 2, math.log(c.com_mass_range[1]) / 2)
            self._terms.append((dr.pseudo_inertia, cfg, dict(alpha_range=alpha, t1_range=t1, t2_range=t2, t3_range=t3)))
        if c.link_mass_range is not None:
            cfg = SceneEntityCfg("robot", body_names=tuple(f"^{re.escape(b)}$" for b in layout.link_bodies))
            alpha = (math.log(c.link_mass_range[0]) / 2, math.log(c.link_mass_range[1]) / 2)
            self._terms.append((dr.pseudo_inertia, cfg, dict(alpha_range=alpha)))
            self.link_body_ids = ent.indexing.body_ids[[ent.body_names.index(b) for b in layout.link_bodies]]
        for act_ids, kp, kd in c.pd_gain_scale:
            cfg = SceneEntityCfg("robot", actuator_ids=list(act_ids))
            self._terms.append((dr.pd_gains, cfg, dict(kp_range=kp, kd_range=kd, operation="scale")))
        if c.armature_range is not None:
            cfg = SceneEntityCfg("robot", joint_names=(".*",))
            term = (dr.joint_armature, cfg, dict(ranges=c.armature_range, operation="scale", shared_random=False))
            if not c.armature_at_startup:
                self._terms.append(term)
            elif not eval_mode:
                self._startup_armature = term
        if c.damping_range is not None:
            cfg = SceneEntityCfg("robot", joint_names=(".*",))
            self._terms.append((dr.joint_damping, cfg, dict(ranges=c.damping_range, operation="scale", shared_random=False)))
        fields = {"geom_friction"}
        if c.com_mass_range is None and not eval_mode:
            fields.add("body_ipos")
        if c.solref_geoms is not None:
            fields.add("geom_solref")
        if c.contact_softness_range is not None:
            if c.solref_geoms is not None:
                raise ValueError("Scheduled foot softness cannot overlap per-episode solref randomization")
            geom_index = {name: i for i, name in enumerate(geom_names)}
            if not c.contact_softness_geoms or not set(c.contact_softness_geoms) <= geom_index.keys():
                raise ValueError("Scheduled foot softness requires the configured foot collision geoms")
            self._contact_softness_ids = ent.indexing.geom_ids[[geom_index[name] for name in c.contact_softness_geoms]]
            nominal, _ = c.contact_softness_range
            opt = sim.mj_model.opt
            if not (opt.disableflags & mujoco.mjtDisableBit.mjDSBL_REFSAFE) and nominal + 1.e-12 < 2 * opt.timestep:
                raise ValueError("The nominal foot time constant is below MuJoCo's two-step refsafe minimum")
            if not eval_mode:
                # Expand before capture so the solver reads per-world solref from the same array throughout training.
                fields.add("geom_solref")
        terms = self._terms.copy()
        if self._startup_armature is not None:
            terms.append(self._startup_armature)
        for func, cfg, _ in terms:
            cfg.resolve(env.scene)
            fields.update(func.model_fields)
        self._startup_mass_recompute = self.no_recompute
        if c.mass_segment_range is not None and not eval_mode:
            if c.link_mass_range is not None or c.com_mass_range is not None:
                raise ValueError("Segment mass randomization cannot overlap per-episode body mass randomization")
            self.mass_body_ids = ent.indexing.body_ids
            self.mass_body_segments = torch.tensor([layout.mass_segment_by_body[name] for name in ent.body_names], device=dev)
            fields.update(dr.body_mass.model_fields)
            fields.add("body_inertia")
            self._startup_mass_recompute = dr.body_mass.recompute
        if c.joint_friction_range is not None and not eval_mode:
            if c.damping_range is not None:
                raise ValueError("Coupled joint friction cannot overlap per-episode joint damping randomization")
            fields.update(dr.joint_friction.model_fields)
            fields.update(dr.joint_damping.model_fields)
        if c.kp_scale_range is not None and not eval_mode:
            self._pd_ids = _position_drive_ids(sim.mj_model, ent.indexing, robot.joint_names, dev)
            self._pd_progress = torch.zeros((), device=dev)
            fields.update(dr.pd_gains.model_fields)
        self.recompute = max((func.recompute for func, _, _ in self._terms), default=RecomputeLevel.none)
        sim.expand_model_fields(tuple(sorted(fields)))
        if self._pd_ids is not None:
            self._nominal_kp = sim.get_default_field("actuator_gainprm")[self._pd_ids, 0]
            self._nominal_kd = -sim.get_default_field("actuator_biasprm")[self._pd_ids, 2]

    # ------------------------------------------------------------------ once per env
    def startup(self, xi: torch.Tensor):
        c, sim, N, dev = self.cfg, self.env.sim, self.env.num_envs, self.env.device
        xi[:, self.layout.slices["friction"]] = (c.nominal_sliding_friction if self.eval_mode else
                                               torch.empty(N, 1, device=dev).uniform_(*c.friction_range))
        # Use the lower endpoint for terrain so it cannot raise equal-priority contact friction.
        sim.model.geom_friction[:, self.ground_geoms, 0] = (c.nominal_sliding_friction if self.eval_mode else
                                                         c.friction_range[0])
        sim.model.geom_friction[:, self.friction_geoms, 0] = xi[:, self.layout.slices["friction"]]
        if c.com_mass_range is None and not self.eval_mode:
            com = torch.stack([torch.empty(N, device=dev).uniform_(lo, hi) for lo, hi in self.spec.com_range], -1)
            xi[:, self.layout.slices["com"]] = com
            default_com = sim.get_default_field("body_ipos")[self.com_body_id]
            sim.model.body_ipos[:, self.com_body_id] = default_com + com
        if "com_mass" in self.layout.slices:
            xi[:, self.layout.slices["com_mass"]] = 1.0
        for name in ("link_mass", "kp", "kd", "armature", "damping", "mass_segment"):
            if name in self.layout.slices:
                xi[:, self.layout.slices[name]] = 1.0
        if "solref" in self.layout.slices:
            xi[:, self.layout.slices["solref"]] = sim.get_default_field("geom_solref")[self.solref_geoms[0]]
        if "qd_tau_scale" in self.layout.slices:
            xi[:, self.layout.slices["qd_tau_scale"]] = 1.0
        if "delay" in self.layout.slices:
            xi[:, self.layout.slices["delay"]] = 0.0
        if c.contact_softness_range is not None:
            nominal, softest = c.contact_softness_range
            compiled = sim.get_default_field("geom_solref")[self._contact_softness_ids, 0]
            if not torch.isclose(compiled, compiled.new_tensor(nominal)).all():
                raise ValueError("Compiled foot time constants do not match the nominal contact softness")
            xi[:, self.layout.slices["contact_softness"]] = nominal
            if not self.eval_mode:
                self._contact_timeconst_sample = compiled.new_empty(N, 1).uniform_(nominal, softest)
                self._nominal_contact_timeconst = nominal
        if c.joint_friction_range is not None:
            nominal = sim.get_default_field("dof_frictionloss")[self.dof_ids]
            xi[:, self.layout.slices["joint_friction"]] = nominal
            if not self.eval_mode:
                self._nominal_joint_friction = nominal
                self._nominal_joint_damping = sim.get_default_field("dof_damping")[self.dof_ids]
                self._joint_friction_sample = nominal.new_empty((N, self.J)).uniform_(*c.joint_friction_range)
        if c.mass_segment_range is not None and not self.eval_mode:
            self._nominal_mass = sim.get_default_field("body_mass")[self.mass_body_ids]
            self._nominal_inertia = sim.get_default_field("body_inertia")[self.mass_body_ids]
            self._mass_sample = self._nominal_mass.new_empty((N, len(self.layout.mass_segment_names))).uniform_(*c.mass_segment_range)
        recompute = self._startup_mass_recompute
        if self._startup_armature is not None:
            func, cfg, params = self._startup_armature
            func(self.env, None, asset_cfg=cfg, **params)
            recompute = max(recompute, func.recompute)
            default = sim.get_default_field("dof_armature")[self.dof_ids]
            actual = sim.model.dof_armature[:, self.dof_ids]
            scale = actual / torch.where(default > 0, default, 1.0)
            xi[:, self.layout.slices["armature"]] = torch.where(default > 0, scale, 1.0)
        if recompute > self.no_recompute:
            sim.recompute_constants(recompute)

    def set_dynamics_scale(self, xi: torch.Tensor, scale: float) -> None:
        """Update per-world physics and the future reset gain range outside rollout capture."""
        if self.eval_mode or scale == self._dynamics_scale:
            return
        if not 0.0 <= scale <= 1.0:
            raise ValueError("Dynamics randomization scale must be in [0, 1]")
        sim, layout = self.env.sim, self.layout
        if self._pd_ids is not None:
            self._pd_progress.fill_(scale)
        if self._contact_timeconst_sample is not None:
            nominal = self._nominal_contact_timeconst
            timeconst = nominal + scale * (self._contact_timeconst_sample - nominal)
            # Write only the time constant, keeping the damping ratio and solimp at their nominal values.
            sim.model.geom_solref[:, self._contact_softness_ids, 0] = timeconst
            xi[:, layout.slices["contact_softness"]] = timeconst
        if self._joint_friction_sample is not None:
            loss = torch.lerp(self._nominal_joint_friction, self._joint_friction_sample, scale)
            damping = torch.lerp(self._nominal_joint_damping, self._joint_friction_sample, scale)
            sim.model.dof_frictionloss[:, self.dof_ids] = loss
            sim.model.dof_damping[:, self.dof_ids] = damping
            xi[:, layout.slices["joint_friction"]] = loss
        if self._mass_sample is not None:
            mass_scale = 1.0 + scale * (self._mass_sample - 1.0)
            body_scale = mass_scale[:, self.mass_body_segments]
            sim.model.body_mass[:, self.mass_body_ids] = self._nominal_mass * body_scale
            sim.model.body_inertia[:, self.mass_body_ids] = self._nominal_inertia * body_scale.unsqueeze(-1)
            xi[:, layout.slices["mass_segment"]] = mass_scale
            sim.recompute_constants(self._startup_mass_recompute)
        self._dynamics_scale = scale

    # ------------------------------------------------------------------ per episode
    def _reset_pd(self, xi: torch.Tensor, *, env_ids: torch.Tensor | None = None, mask: torch.Tensor | None = None):
        """Apply independent Kp and Kd draws using fixed-size tensors for a masked reset."""
        c = self.cfg
        n = xi.shape[0] if env_ids is None else len(env_ids)
        kp = self._nominal_kp.new_empty((n, self.J)).uniform_(*c.kp_scale_range)
        kd = self._nominal_kd.new_empty((n, self.J)).uniform_(*c.kd_scale_range)
        kp = 1.0 + self._pd_progress * (kp - 1.0)
        kd = 1.0 + self._pd_progress * (kd - 1.0)
        rows = slice(None) if env_ids is None else env_ids
        model = self.env.sim.model
        index = (rows if env_ids is None else env_ids[:, None], self._pd_ids)
        gain_index, position_index, velocity_index = index + (0,), index + (1,), index + (2,)
        gain = self._nominal_kp * kp
        position_bias, velocity_bias = -gain, -self._nominal_kd * kd
        kp_slice, kd_slice = self.layout.slices["kp"], self.layout.slices["kd"]
        if mask is not None:
            masked = mask.unsqueeze(-1)
            kp = torch.where(masked, kp, xi[:, kp_slice])
            kd = torch.where(masked, kd, xi[:, kd_slice])
            gain = torch.where(masked, gain, model.actuator_gainprm[gain_index])
            position_bias = torch.where(masked, position_bias, model.actuator_biasprm[position_index])
            velocity_bias = torch.where(masked, velocity_bias, model.actuator_biasprm[velocity_index])
        xi[rows, kp_slice], xi[rows, kd_slice] = kp, kd
        model.actuator_gainprm[gain_index] = gain
        model.actuator_biasprm[position_index] = position_bias
        model.actuator_biasprm[velocity_index] = velocity_bias

    def reset_masked(self, xi: torch.Tensor, mask: torch.Tensor):
        """Reset joint offsets and scheduled PD drives in the selected worlds."""
        if self.eval_mode:
            return
        sl = self.layout.slices["joint_offset"]
        new = (2 * torch.rand(xi.shape[0], self.J, device=xi.device) - 1) * self.joint_offset_half
        xi[:, sl] = torch.where(mask.unsqueeze(-1), new, xi[:, sl])
        if self._pd_ids is not None:
            self._reset_pd(xi, mask=mask)

    def reset(self, xi: torch.Tensor, env_ids: torch.Tensor):
        if self.eval_mode:
            return
        c, sim, env, L = self.cfg, self.env.sim, self.env, self.layout
        n, dev = len(env_ids), env.device
        xi[env_ids, L.slices["joint_offset"]] = (2 * torch.rand(n, self.J, device=dev) - 1) * self.joint_offset_half
        if self._pd_ids is not None:
            self._reset_pd(xi, env_ids=env_ids)
        if c.solref_geoms is not None:
            tc = torch.empty(n, 1, device=dev).uniform_(*c.solref_timeconst)
            dr_ = torch.empty(n, 1, device=dev).uniform_(*c.solref_dampratio)
            sim.model.geom_solref[env_ids[:, None], self.solref_geoms, 0] = tc
            sim.model.geom_solref[env_ids[:, None], self.solref_geoms, 1] = dr_
            xi[env_ids, L.slices["solref"]] = torch.cat((tc, dr_), -1)
        for func, cfg, params in self._terms:
            func(env, env_ids, asset_cfg=cfg, **params)
        if self.recompute > self.no_recompute:
            sim.recompute_constants(self.recompute)
        # read the applied values back into xi
        if c.com_mass_range is not None:
            b = self.com_body_id
            xi[env_ids, L.slices["com_mass"]] = (sim.model.body_mass[env_ids, b] / sim.get_default_field("body_mass")[b]).unsqueeze(-1)
            xi[env_ids, L.slices["com"]] = sim.model.body_ipos[env_ids, b] - sim.get_default_field("body_ipos")[b]
        if c.link_mass_range is not None:
            b = self.link_body_ids
            xi[env_ids, L.slices["link_mass"]] = sim.model.body_mass[env_ids[:, None], b] / sim.get_default_field("body_mass")[b]
        if c.pd_gain_scale:
            kp = torch.ones(n, self.J, device=dev)
            kd = torch.ones(n, self.J, device=dev)
            for act in env.robot.actuators:
                kp[:, act.target_ids] = act.stiffness[env_ids] / act.default_stiffness[env_ids]
                kd[:, act.target_ids] = act.damping[env_ids] / act.default_damping[env_ids]
            xi[env_ids, L.slices["kp"]], xi[env_ids, L.slices["kd"]] = kp, kd
        if c.armature_range is not None and not c.armature_at_startup:
            xi[env_ids, L.slices["armature"]] = sim.model.dof_armature[env_ids[:, None], self.dof_ids] / sim.get_default_field("dof_armature")[self.dof_ids]
        if c.damping_range is not None:
            default = sim.get_default_field("dof_damping")[self.dof_ids]
            xi[env_ids, L.slices["damping"]] = torch.where(default > 0, sim.model.dof_damping[env_ids[:, None], self.dof_ids] / default.clamp(min=1e-9), 1.0)
        # sensing terms (they shape what the policy reads, so the world model and critic get them too)
        s = self.spec.sensing
        if s.imu is not None:
            xi[env_ids, L.slices["imu_tilt"]] = torch.empty(n, 2, device=dev).uniform_(-s.imu.tilt, s.imu.tilt)
            xi[env_ids, L.slices["gyro_bias"]] = torch.empty(n, 3, device=dev).uniform_(-s.imu.gyro_bias, s.imu.gyro_bias)
        if s.joint_vel_filter is not None:
            xi[env_ids, L.slices["qd_tau_scale"]] = torch.empty(n, 1, device=dev).uniform_(*s.joint_vel_filter.tau_scale_range)
