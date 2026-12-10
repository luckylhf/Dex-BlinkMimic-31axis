"""Robot description shared by the motion library, FK, MDP and simulator.

Each robot lives in its own package ``blinkmimic/<name>/`` whose ``<name>_constants.py`` defines
``SPEC``: the MJCF, joint/body names, actuators (an mjlab ``EntityCfg``) and the motion format.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from dataclasses import field
from typing import Callable, TYPE_CHECKING

import numpy as np
if TYPE_CHECKING:
    from mjlab.entity import EntityCfg

from .dex import BASELINE_CASE, canonical_case
from .dr import DomainRandCfg
from .sensing import SensingCfg

# (root position (T,3), root quaternion wxyz (T,4), joint positions (T,J) in joint_names order, fps)
MotionArrays = tuple[np.ndarray, np.ndarray, np.ndarray, float]


@dataclass(frozen=True)
class RobotSpec:
    name: str
    mjcf_path: str
    """Robot MJCF; the simulated entity and the torch FK are both built from it."""
    joint_names: tuple[str, ...]
    """Actuated joints in motion-file / action order (must equal the MJCF joint order)."""
    tracked_bodies: tuple[str, ...]
    """Bodies in the reference interface and reward; the first is the root (anchor)."""
    default_joint_pos: dict[str, float]
    """Regex -> nominal joint position; actions are offsets from it."""
    action_scale: dict[str, float]
    """Joint name -> action scale (rad per unit action)."""
    com_body: str
    """Body whose center of mass is randomized (part of the sim context xi)."""
    com_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    robot_cfg: Callable[[], EntityCfg]
    motion_dir: str
    motion_glob: str
    load_motion: Callable[[str], MotionArrays]
    dr: DomainRandCfg = field(default_factory=DomainRandCfg)
    """Simulator randomization (default: the paper's G1 setup)."""
    sensing: SensingCfg = field(default_factory=SensingCfg)
    """How the policy observation is sensed (default: true state plus Table A.1 noise)."""
    feet: tuple[str, ...] = ("left_ankle_roll_link", "right_ankle_roll_link")
    contact_z: float = 0.045
    mirror_joints: tuple[tuple[str, float], ...] = ()
    head_speed_limits: dict[str, float] = field(default_factory=dict)
    reward_extra_bodies: tuple[str, ...] = ()
    """Extra bodies in the same tracking reward, without changing reference or critic shapes."""
    reward_extra_body_weights: tuple[float, ...] | None = None
    """Relative error weights in reward_extra_bodies order. None gives all bodies equal weight."""
    njmax: int = 500
    nconmax: int = 128
    """MuJoCo-Warp constraint / contact capacity per world."""
    case: str | None = None
    case_sha256: str | None = None
    action_clip: float = 20.0
    action_soft_clip: float | None = None
    clip_joint_targets: bool = False
    log_action_limits: bool = False
    mirror_check_joint_targets: bool = False
    action_smoothing_reference_rad: float | None = None
    action_noise_std_rad: float | None = None

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def default_joint_pos_list(self) -> list[float]:
        out = []
        for name in self.joint_names:
            val = 0.0
            for pat, v in self.default_joint_pos.items():
                if re.fullmatch(pat, name):
                    val = v
            out.append(val)
        return out

    def action_scale_list(self) -> list[float]:
        return [self.action_scale[n] for n in self.joint_names]

    @property
    def has_action_delay(self) -> bool:
        """Whether any actuator delays its command (then s_{t+1} also depends on a_{t-1})."""
        if self.dr.target_delay_steps:
            return True
        art = self.robot_cfg().articulation
        return art is not None and any(act.delay_max_lag > 0 for act in art.actuators)


def get_robot(name: str, case: str | None = None) -> RobotSpec:
    """Load a robot specification, with an optional Dex actuator case."""
    module = importlib.import_module(f"blinkmimic.{name}.{name}_constants")
    if name == "dex":
        return module.make_robot(case)
    if case is not None:
        raise ValueError(f"Robot {name} does not support actuator cases")
    return module.SPEC


def get_checkpoint_robot(args: dict, case: str | None = None) -> RobotSpec:
    """Reconstruct the actuator case used to train a checkpoint."""
    name = args["robot"]
    if name != "dex":
        return get_robot(name, case)
    recorded_case = args.get("robot_case")
    saved_case = BASELINE_CASE if recorded_case is None else canonical_case(recorded_case)
    if case is not None and canonical_case(case) != saved_case:
        raise ValueError(f"Checkpoint uses robot case {saved_case!r}, requested {case!r}")
    robot = get_robot(name, saved_case)
    digest = args.get("robot_case_sha256")
    if (recorded_case is not None or digest is not None) and digest != robot.case_sha256:
        raise ValueError(f"Configured parameters for robot case {saved_case!r} do not match the checkpoint")
    return robot
