"""Left-right (sagittal-plane) mirror of states, actions and sim context, for world-model data augmentation.

The mirror is the reflection M = diag(1, -1, 1) of the world y axis: positions and linear velocities
map to M x, rotations to M R M, angular velocities (pseudo-vectors) to -M w, and joints to their
left/right partner, with the sign flipped for roll and yaw joints (and the waist's roll and yaw).
"""

from __future__ import annotations

import torch

from .robot import RobotSpec

_FLIP_TYPES = ("roll", "yaw")


class Mirror:
    def __init__(self, robot: RobotSpec, xi_slices: dict, device: str, *, mass_segment_names: tuple[str, ...] = ()):
        names = list(robot.joint_names)
        perm, sign = [], []
        for i, n in enumerate(names):
            partner, value = robot.mirror_joints[i] if robot.mirror_joints else (
                n.replace("left_", "@").replace("right_", "left_").replace("@", "right_"),
                -1.0 if any(f"_{t}_" in n for t in _FLIP_TYPES) else 1.0)
            perm.append(names.index(partner))
            sign.append(value)
        if any(perm[perm[i]] != i or sign[i] * sign[perm[i]] != 1 for i in range(len(names))):
            raise ValueError("Mirror mapping must be an involution")
        self.perm = torch.tensor(perm, device=device)
        self.sign = torch.tensor(sign, device=device)
        self.M = torch.diag(torch.tensor([1.0, -1.0, 1.0], device=device))
        self.xi_slices = xi_slices
        joint_parameters = {"armature", "joint_friction", "kp", "kd"}
        unknown = set(xi_slices) - joint_parameters - {
            "friction", "joint_offset", "com", "mass_segment", "delay", "contact_softness",
        }
        assert not unknown, f"mirror of sim-context entries {unknown} not defined"
        if "mass_segment" in xi_slices:
            bounds = xi_slices["mass_segment"]
            if len(mass_segment_names) != bounds.stop - bounds.start:
                raise ValueError("Mirror requires names for all mass segments")
            by_name = {name: i for i, name in enumerate(mass_segment_names)}
            partners = (name.replace('_l_', '_SIDE_').replace('_r_', '_l_').replace('_SIDE_', '_r_')
                        for name in mass_segment_names)
            self.mass_perm = torch.tensor([by_name[name] for name in partners], device=device)

    def joints(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.perm] * self.sign

    def state(self, S):
        p, R, v, w, q, qd = S
        M = self.M
        return (p @ M, M @ R @ M, v @ M, -(w @ M), self.joints(q), self.joints(qd))

    def xi(self, xi: torch.Tensor) -> torch.Tensor:
        out = xi.clone()
        sl = self.xi_slices["joint_offset"]
        out[..., sl] = self.joints(xi[..., sl])
        c = self.xi_slices["com"]
        out[..., c.start + 1] = -xi[..., c.start + 1]  # lateral COM offset
        for name in ("armature", "joint_friction", "kp", "kd"):
            if name in self.xi_slices:
                sl = self.xi_slices[name]
                out[..., sl] = xi[..., sl][..., self.perm]
        if (mass := self.xi_slices.get("mass_segment")) is not None:
            out[..., mass] = xi[..., mass][..., self.mass_perm]
        # Delay groups pair both sides, and contact softness is shared by both feet.
        return out


def _eligible_mirrored_targets(w, mirror, q, target_spec):
    default_q, action_scale, q_lo, q_hi = target_spec
    joint_offset = mirror.joints(w["xi"][..., mirror.xi_slices["joint_offset"]])
    origin = default_q + joint_offset
    current = origin + action_scale * mirror.joints(w["a"])
    previous = origin + action_scale * mirror.joints(w["a_prev"])
    # At reset the simulator holds q even though it records a zero previous action.
    previous = torch.where((w["ep_step"] == 0).unsqueeze(-1), mirror.joints(q), previous)
    # Allow for rounding when recovering the target from the stored executed action.
    lo, hi = q_lo - 1e-6, q_hi + 1e-6
    return ((current >= lo) & (current <= hi) & (previous >= lo) & (previous <= hi)).all(dim=(-2, -1))


def mirror_windows(w, mirror, n, bounds=None, diagnostics=None, *, target_spec=None):
    """Mirror up to n windows with optional state and actuator-target validity checks.

    Original windows remain uniform replay draws. For projected targets, a batch with no
    eligible mirrors keeps the original windows and shape, including all transition flags.
    """
    from .mdp import flatten_state, unflatten_state

    out = dict(w)
    indices = slice(0, n)
    has_eligible = None
    if bounds is not None or target_spec is not None:
        joint_end = 13 + len(mirror.perm)
        assert w["s"].shape[-1] == 13 + 2 * len(mirror.perm)
        q, q_next = w["s"][..., 13:joint_end], w["s1"][..., 13:joint_end]
        eligible = None
        if bounds is not None:
            lo, hi = bounds
            eligible = ((q >= lo) & (q <= hi) & (q_next >= lo) & (q_next <= hi)).all(dim=(-2, -1))
        if target_spec is not None:
            valid_targets = _eligible_mirrored_targets(w, mirror, q, target_spec)
            eligible = valid_targets if eligible is None else eligible & valid_targets
        count = eligible.sum()
        if target_spec is None:
            torch._assert_async(count > 0, "No physically valid Dex mirror windows in replay batch")
        else:
            has_eligible = count > 0
        ranked = torch.argsort((~eligible).to(torch.int32), stable=True)
        indices = ranked[torch.arange(n, device=w["s"].device) % count.clamp(min=1)]
        if diagnostics is not None:
            diagnostics["eligible"].add_(count)
            diagnostics["replacement_batches"].add_(((count > 0) & (count < n)).long())
    elif diagnostics is not None:
        diagnostics["eligible"].add_(w["s"].shape[0])

    if diagnostics is not None:
        diagnostics["batches"].add_(1)
        diagnostics["mirrored"].add_(n if has_eligible is None else has_eligible.long() * n)

    def mirror_state(x):
        return flatten_state(mirror.state(unflatten_state(x)))

    transforms = {"s": mirror_state, "s1": mirror_state, "a": mirror.joints, "a_prev": mirror.joints, "xi": mirror.xi}
    if bounds is not None or target_spec is not None:
        transforms.update({key: None for key in ("mask", "cut", "ep_step") if key in w})
    for key, transform in transforms.items():
        original = w[key]
        front = original[indices]
        if transform is not None:
            front = transform(front)
        if has_eligible is not None:
            front = torch.where(has_eligible, front, original[:n])
        out[key] = torch.cat((front, original[n:]))
    return out
