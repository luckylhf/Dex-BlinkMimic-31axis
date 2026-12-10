"""Action limiting and training-time command delay."""

from __future__ import annotations

import torch

TARGET_DELAY_GROUPS = ("legs", "feet", "waist", "arms")


def soft_clip_action(a: torch.Tensor, start: float, limit: float) -> torch.Tensor:
    """Keep small actions linear and smoothly saturate larger actions."""
    magnitude = a.abs()
    width = limit - start
    saturated = a.sign() * (start + width * torch.tanh((magnitude - start) / width))
    return torch.where(magnitude <= start, a, saturated)


def project_action(
    a: torch.Tensor,
    q0: torch.Tensor,
    alpha: torch.Tensor,
    q_lo: torch.Tensor,
    q_hi: torch.Tensor,
    action_clip: float,
    offset: torch.Tensor | float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the normalized executed action and the position target in radians."""
    origin = q0 + offset
    requested = origin + alpha * a.clamp(-action_clip, action_clip)
    target = requested.clamp(min=q_lo, max=q_hi)
    return (target - origin) / alpha, target


def action_before_step(a_prev, reset_q, q0, alpha, offset, ep_step):
    """Recover the held target at reset while keeping zero history in the actor observation."""
    reset_action = (reset_q - q0 - offset) / alpha
    return torch.where((ep_step == 0).unsqueeze(-1), reset_action, a_prev)


def dynamics_progress(iteration: int, start: int, ramp: int) -> float:
    """Increase the randomized range in 5% increments, as in the 50K training curriculum."""
    return min(max(iteration - start, 0) * 20 // ramp, 20) / 20


class JointTargetDelay:
    """Grouped integer delay on the physics clock with a graph-capturable ring buffer."""

    def __init__(self, num_envs, joint_names, max_steps, device):
        groups = {'hip': 0, 'knee': 0, 'ankle': 1, 'waist': 2, 'shoulder': 3, 'elbow': 3, 'wrist': 3, 'head': 3}
        self.groups = torch.tensor([groups[name.split('_', 1)[0]] for name in joint_names], device=device)
        self.lags = torch.zeros(num_envs, len(TARGET_DELAY_GROUPS), dtype=torch.long, device=device)
        self.max_lag = torch.zeros((), dtype=torch.long, device=device)
        self.history = torch.zeros(num_envs, max_steps + 1, len(joint_names), device=device)
        self.head = torch.zeros(1, dtype=torch.long, device=device)

    def reset(self, env_ids, q):
        self.history[env_ids] = q.unsqueeze(1)
        self.lags[env_ids] = self._sample_lags(q.shape[0])

    def reset_masked(self, mask, q):
        self.history.copy_(torch.where(mask[:, None, None], q.unsqueeze(1), self.history))
        self.lags.copy_(torch.where(mask[:, None], self._sample_lags(q.shape[0]), self.lags))

    def _sample_lags(self, count):
        return (torch.rand(count, self.lags.shape[1], device=self.lags.device) * (self.max_lag + 1)).long()

    def step(self, target):
        self.history.index_copy_(1, self.head, target.unsqueeze(1))
        slots = (self.head - self.lags[:, self.groups]) % self.history.shape[1]
        delayed = self.history.gather(1, slots.unsqueeze(1)).squeeze(1)
        self.head.add_(1).remainder_(self.history.shape[1])
        return delayed
