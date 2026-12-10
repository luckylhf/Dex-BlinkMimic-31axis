"""Analytic MDP heads shared by the simulator and the world model (SuperMimic paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: root position, rotation matrix, world linear/angular
velocity of the root link frame, joint positions and velocities. ``J`` is the number of joints.
"""

from __future__ import annotations

from dataclasses import dataclass
import os

import torch

from .control import action_before_step
from .kinematics import Kinematics
from .motion import CONTROL_DT, MotionLib
from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, mat_to_quat, rot_angle_sq, yaw_mat
from .sensing import SensingCfg, obs_noise


def state_dim(J: int) -> int:
    return 3 + 4 + 3 + 3 + J + J


def obs_dim(J: int) -> int:
    return J + J + 3 + 3 + J + 6 + (3 if os.environ.get("DEX_ROOT_FEEDBACK")=="1" else 0)


def obs_scale(J: int) -> torch.Tensor:
    # normalization of the obs before the policy (qd and angular velocity are large)
    return torch.cat(
        (torch.ones(J), torch.full((J,), 0.1), torch.full((3,), 0.25), torch.ones(3), torch.ones(J), torch.ones(6))
    )


MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8
    reference_aware_joint_limits: bool = False


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
    J = (x.shape[-1] - 13) // 2
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13 : 13 + J], x[..., 13 + J :]


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(mm3(H.transpose(-1, -2), R)),
            mv3(Rt, v),
            mv3(Rt, w),
            q,
            qd,
        ),
        -1,
    )


def inv_dim(J: int) -> int:
    return 1 + 6 + 3 + 3 + J + J



class MDP:
    def __init__(self, kin: Kinematics, motion: MotionLib, default_q: torch.Tensor, xi_dim: int,
                 sensing: SensingCfg = SensingCfg(), cfg: RewardCfg = RewardCfg()):  # fmt: skip
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        J = default_q.shape[0]
        self.num_j = J
        self.obs_dim, self.xi_dim = obs_dim(J), xi_dim
        self.critic_extra = J + len(kin.tracked_idx) * 3 + 3 + 6 + self.xi_dim
        self.obs_noise = obs_noise(sensing, J).to(dev)
        self.obs_scale = obs_scale(J).to(dev)
        self.root_feedback = os.environ.get("DEX_ROOT_FEEDBACK") == "1"
        robot = kin.robot_spec
        self.contact_z = robot.contact_z
        self.body_error_weights = None
        extra_weights = robot.reward_extra_body_weights
        if extra_weights is not None:
            weights = default_q.new_tensor((1.0,) * len(kin.tracked_idx) + extra_weights)
            self.body_error_weights = weights / weights.sum()
        self.action_smoothing_reference_rad = robot.action_smoothing_reference_rad
        if self.action_smoothing_reference_rad is not None:
            self.action_scale = default_q.new_tensor(robot.action_scale_list())
            self.smoothing_scale = self.action_scale / self.action_smoothing_reference_rad
        if self.root_feedback:
            self.obs_noise = torch.cat((self.obs_noise,torch.full((3,),.01,device=dev)))
            self.obs_scale = torch.cat((self.obs_scale,torch.ones(3,device=dev)))

        # InstantTrack contact reward (training only): tracked-body indices of the feet, set by the trainer
        self.feet: list[int] = []

    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi, f) -> torch.Tensor:
        """Noise-free proprioceptive observation (+ reference-relative root orientation)."""
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1 : 1 + q.shape[-1]]
        g_b = -R[..., 2, :]  # R^T (0,0,-1)
        rel = mat_to_6d(mm3(Rt, self.motion.root_R[f]))
        fields=(q-self.default_q-dq0,qd,mv3(Rt,w),g_b,a_prev,rel)
        if self.root_feedback:
            fields += (mv3(yaw_mat(R).transpose(-1,-2),self.motion.root_p[f]-p).clamp(-3.,3.),)
        return torch.cat(fields,-1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    # ---------------- reward / termination ----------------
    def previous_smoothing_action(self, a_prev, q, xi, ep_step):
        if self.action_smoothing_reference_rad is None:
            return a_prev
        # At reset both the physical joints and their targets are set to q. Keep the policy's a_prev at zero.
        offset = xi[..., 1 : 1 + self.num_j]
        return action_before_step(a_prev, q, self.default_q, self.action_scale, offset, ep_step)

    def action_rate(self, a, a_prev):
        delta = a - a_prev
        if self.action_smoothing_reference_rad is not None:
            # The fixed nominal pose and the episode's joint offset cancel between adjacent targets.
            delta = delta * self.smoothing_scale
        return delta.square().sum(-1)

    def _mean_body_error(self, error):
        if self.body_error_weights is None:
            return error.mean(-1)
        # Normalize the weighted mean so adding a low-weight body keeps the same reward scale.
        return (error * self.body_error_weights).sum(-1)

    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0, w_root: float = 0.0, root_std: float = 1.0):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f.

        ``w_contact`` > 0 adds the InstantTrack contact term: a smooth foot-contact indicator (ankle-roll
        origin below the robot's threshold) matched to the reference's contact state, plus low horizontal
        foot speed while the reference foot is down. Evaluation keeps ``w_contact = 0``."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd, reward_bodies=True)
        rp, rR = m.root_p[f], m.root_R[f]
        if self.kin.reward_idx == self.kin.tracked_idx:
            rbp, rbR, rbv, rbw = m.body_state(f)
        else:
            rbp, rbR, rbv, rbw = self.kin.forward(*m.ref_state(f), reward_bodies=True)
        # reference bodies re-anchored to the robot's root (xy + yaw), as in BeyondMimic
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), rbp - rp.unsqueeze(-2))
        ref_bR = mm3(dR.unsqueeze(-3), rbR)
        e_pos = self._mean_body_error(((ref_bp - bp) ** 2).sum(-1))
        e_ori = self._mean_body_error(rot_angle_sq(ref_bR, bR))
        e_lv = self._mean_body_error(((rbv - bv) ** 2).sum(-1))
        e_av = self._mean_body_error(((rbw - bw) ** 2).sum(-1))
        e_rp = ((rp - p) ** 2).sum(-1)
        e_ro = rot_angle_sq(rR, R)
        r_track = (
            torch.exp(-e_pos / c.body_pos_std**2)
            + torch.exp(-e_ori / c.body_ori_std**2)
            + torch.exp(-e_lv / c.body_linvel_std**2)
            + torch.exp(-e_av / c.body_angvel_std**2)
            + 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
            + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
        )
        r_rate = self.action_rate(a, a_prev)
        soft_lo, soft_hi = self.soft_lo, self.soft_hi
        if c.reference_aware_joint_limits:
            # Let a legal reference use the near-limit band on its own side.
            # A reference beyond the hard range cannot grant more clearance.
            q_ref = m.q[f].clamp(self.kin.q_lo, self.kin.q_hi)
            soft_lo = torch.minimum(soft_lo, q_ref)
            soft_hi = torch.maximum(soft_hi, q_ref)
        r_lim = (torch.relu(q - soft_hi) + torch.relu(soft_lo - q)).sum(-1)
        r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if w_contact > 0:
            fz, rz = bp[..., self.feet, 2], rbp[..., self.feet, 2]
            c_sim = torch.sigmoid((self.contact_z - fz) / 0.005)
            rc = getattr(m, "ref_contact", None)  # --ref_contact_fix calibrates the reference per clip.
            c_ref = rc[f] if rc is not None else (rz < self.contact_z).float()
            slip = (bv[..., self.feet, :2] ** 2).sum(-1)
            r_contact = (1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3**2)
            r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
        if w_root > 0:
            r = r - w_root * (torch.sqrt(1+e_rp/root_std**2)-1)*CONTROL_DT
        if terms:
            return r, {
                "track": r_track * CONTROL_DT,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_limit": r_lim,
            }
        return r

    def termination(self, S, f) -> torch.Tensor:
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        return (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        alive = (1 - torch.sigmoid((e_z - self.cfg.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - self.cfg.term_tilt) / tt))
        return 1 - alive

    def critic_features(self, S, f, xi) -> torch.Tensor:
        """Critic input: invariant state, goal, sim context, and robot-vs-reference errors."""
        m = self.motion
        p, R, v, w, q, qd = S
        H = yaw_mat(R)
        Ht = H.transpose(-1, -2)
        rp, rR = m.root_p[f], m.root_R[f]
        rbp, rbR, rbv, rbw = m.body_state(f)
        bp = self.kin.forward(p, R, v, w, q, qd)[0]
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), rbp - rp.unsqueeze(-2))
        e_body = mv3(Ht.unsqueeze(-3), ref_bp - bp).flatten(-2)
        e_root = mv3(Ht, rp - p)
        rel = mat_to_6d(mm3(R.transpose(-1, -2), rR))
        return torch.cat((invariant_features(S), m.q[f] - q, e_body, e_root, rel, xi), -1)
