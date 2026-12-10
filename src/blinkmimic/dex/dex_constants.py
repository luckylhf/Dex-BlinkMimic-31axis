"""Dex robot cases and the shared motion contract."""
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from functools import cache, partial
from pathlib import Path

import mujoco
import numpy as np

from blinkmimic.dr import DomainRandCfg
from blinkmimic.robot import RobotSpec
from blinkmimic.dex import BASELINE_CASE, canonical_case
from dex_mimic.common import sha
from dex_mimic.data.heldout import SOURCE_FILES, evaluation_hashes, reject_evaluation
from dex_mimic.paths import ASSETS, ROOT, model_mjcf

MANIFEST = json.loads((ASSETS / 'model.json').read_text())
XML = model_mjcf(MANIFEST)
HEAD_ACTUATORS = MANIFEST.get('head_actuators', {})
NAMES = tuple(MANIFEST['joint_names'])
_CONFIG = json.loads(Path(__file__).with_name('robot_cases.json').read_text())
ROBOT_CASES = tuple(_CONFIG['cases'])
DEFAULT_CASE = _CONFIG['default_case']

TRACKED = ('pelvis','hip_roll_l_link','knee_pitch_l_link','ankle_roll_l_link',
           'hip_roll_r_link','knee_pitch_r_link','ankle_roll_r_link','waist_pitch_link',
           'shoulder_roll_l_link','elbow_pitch_l_link','wrist_roll_l_link',
           'shoulder_roll_r_link','elbow_pitch_r_link','wrist_roll_r_link')
FOOT_CAPSULES = tuple(f'ankle_roll_{side}_link_collision_{index}' for side in ('l', 'r') for index in range(7))


@dataclass(frozen=True)
class JointParameters:
    name: str
    kp: float
    kd: float
    armature: float
    frictionloss: float
    viscous_damping: float
    effort_limit: float
    q0: float
    action_scale: float


def _select_case(case: str | None) -> str:
    if case is None:
        case = DEFAULT_CASE if HEAD_ACTUATORS else BASELINE_CASE
    case = canonical_case(case)
    if case not in ROBOT_CASES:
        raise ValueError(f'Unknown Dex robot case {case!r}. Choose from {", ".join(ROBOT_CASES)}.')
    if case != BASELINE_CASE and not HEAD_ACTUATORS:
        raise ValueError(f'Dex robot case {case!r} requires the 31-axis asset.')
    return case


def _number(value, label: str, *, minimum: float | None = None, positive: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number.')
    if positive and value <= 0:
        raise ValueError(f'{label} must be positive.')
    if minimum is not None and value < minimum:
        raise ValueError(f'{label} must be at least {minimum}.')
    return float(value)


def _pair(values, label: str, *, positive: bool = False) -> tuple[float, float]:
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError(f'{label} must contain two values.')
    a, b = (_number(value, label, minimum=0, positive=positive) for value in values)
    return a, b


@cache
def _contact_parameters(case: str) -> dict:
    config = _CONFIG['cases'][case].get('contact')
    if config is None:
        return {}
    label = f'{case} contact'
    geom_name = config['terrain_geom']
    if not isinstance(geom_name, str) or not geom_name.strip():
        raise ValueError(f'{label} terrain_geom must be a geom name.')
    friction_range = _pair(config['training_sliding_friction'], f'{label} training_sliding_friction')
    if friction_range[0] >= friction_range[1]:
        raise ValueError(f'{label} training_sliding_friction bounds must be strictly increasing.')
    contact = dict(
        foot_solref=_pair(config['foot_solref'], f'{label} foot_solref', positive=True),
        terrain_geom=geom_name, training_sliding_friction=friction_range,
        nominal_sliding_friction=_number(config['nominal_sliding_friction'], f'{label} nominal_sliding_friction', minimum=0),
    )
    if 'training_foot_timeconst' in config:
        limits = _pair(config['training_foot_timeconst'], f'{label} training_foot_timeconst', positive=True)
        if not limits[0] == contact['foot_solref'][0] < limits[1]:
            raise ValueError(f'{label} training_foot_timeconst must start at the nominal foot time constant and increase.')
        contact['training_foot_timeconst'] = limits
    return contact


@cache
def _joint_parameters(case: str) -> tuple[JointParameters, ...]:
    config = _CONFIG['cases'][case]
    joints = []
    for name in NAMES:
        label = f'Dex robot case {case!r}, joint {name!r}'
        groups = [group for pattern, group in config['joint_groups'].items() if re.fullmatch(pattern, name)]
        if len(groups) != 1:
            raise ValueError(f'{label} must match exactly one actuator group. Found {len(groups)}.')
        group = groups[0]
        limits = MANIFEST['joint_limits'][name]
        kp = _number(group['kp'], f'{label} Kp', positive=True)
        effort = _number(float(limits['effort']), f'{label} effort limit', positive=True)
        scale = config['action_scale']
        if scale == 'half_effort_over_kp':
            scale = 0.5 * effort / kp
        defaults = [value for pattern, value in config['q0'].items() if re.fullmatch(pattern, name)]
        if len(defaults) > 1:
            raise ValueError(f'{label} matches multiple q0 entries.')
        q0 = _number(defaults[0] if defaults else 0., f'{label} q0')
        if not float(limits['lower']) <= q0 <= float(limits['upper']):
            raise ValueError(f'{label} q0 {q0} is outside the joint limits.')
        joints.append(JointParameters(
            name=name, kp=kp, kd=_number(group['kd'], f'{label} Kd', minimum=0),
            armature=_number(group.get('armature', config.get('armature')), f'{label} armature', minimum=0),
            frictionloss=_number(config['frictionloss'], f'{label} frictionloss', minimum=0),
            viscous_damping=_number(config['viscous_damping'], f'{label} viscous damping', minimum=0),
            effort_limit=effort, q0=q0, action_scale=_number(scale, f'{label} action scale', positive=True),
        ))
    return tuple(joints)


def joint_parameters(case: str | None = None) -> tuple[JointParameters, ...]:
    """Resolved actuator parameters in the shared model and policy joint order."""
    return _joint_parameters(_select_case(case))


def profile(name: str, case: str | None = None) -> tuple[float, float, float]:
    joint = joint_parameters(case)[NAMES.index(name)]
    return joint.kp, joint.kd, joint.armature

def get_spec(*, foot_solref: tuple[float, float] | None = None):
    spec=mujoco.MjSpec.from_file(str(XML))
    for sensor in list(spec.sensors):
        if sensor.name.endswith('_joint_torque'):spec.delete(sensor)
    for actuator in list(spec.actuators):spec.delete(actuator)
    for geom in list(spec.worldbody.geoms):spec.delete(geom)
    if foot_solref is not None:
        # Set solref on the contact capsules, keeping all other collision defaults and visual geoms intact.
        capsules = {geom.name: geom for geom in spec.geoms if geom.type == mujoco.mjtGeom.mjGEOM_CAPSULE}
        if missing := set(FOOT_CAPSULES) - capsules.keys():
            raise ValueError(f'Dex contact capsules missing: {sorted(missing)}')
        for name in FOOT_CAPSULES:
            capsules[name].solref = foot_solref
    return spec

def get_robot_cfg(case: str | None = None):
    from mjlab.actuator import BuiltinPositionActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    case = _select_case(case)
    joints = _joint_parameters(case)
    contact = _contact_parameters(case)
    acts = tuple(BuiltinPositionActuatorCfg(
        target_names_expr=(joint.name,), stiffness=joint.kp, damping=joint.kd,
        armature=joint.armature, frictionloss=joint.frictionloss,
        viscous_damping=joint.viscous_damping, effort_limit=joint.effort_limit,
    ) for joint in joints)
    return EntityCfg(
        spec_fn=partial(get_spec, foot_solref=contact['foot_solref']) if contact else get_spec,
        sort_actuators=True,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0., 0., .97), joint_pos={joint.name: joint.q0 for joint in joints}, joint_vel={'.*': 0.},
        ),
        articulation=EntityArticulationInfoCfg(actuators=acts, soft_joint_pos_limit_factor=1.),
    )

def load_dex_npz(path, *, allow_evaluation=False):
    with np.load(path,allow_pickle=False) as z:
        if not allow_evaluation:
            if 'evaluation_only' in z and bool(z['evaluation_only']):
                raise ValueError(f'{path}: evaluation motion is not eligible for training')
            heldout = evaluation_hashes()
            if heldout:
                identity = {key: str(z[key]) for key in (*SOURCE_FILES, 'input_sha256') if key in z}
                reject_evaluation(dict(identity, output_sha256=sha(path)), heldout, path)
        if tuple(z['joint_names'].tolist())!=NAMES:raise ValueError(f'{path}: joint order')
        if str(z['model_sha256'])!=MANIFEST['model_sha256']:raise ValueError(f'{path}: model hash')
        if str(z['quat_order'])!='wxyz' or float(z['fps'])!=50.:raise ValueError(f'{path}: frame convention')
        root=z['body_names'].tolist().index('pelvis')
        p,q,j=z['body_pos_w'][:,root].copy(),z['body_quat_w'][:,root].copy(),z['joint_pos'].copy()
        if j.shape != (len(p), len(NAMES)) or len(j)<33 or not all(np.isfinite(x).all() for x in (p,q,j)):raise ValueError(f'{path}: invalid motion')
        return p,q,j,50.

def make_robot(case: str | None = None) -> RobotSpec:
    case = _select_case(case)
    joints = joint_parameters(case)
    config = _CONFIG['cases'][case]
    joint_values = [asdict(joint) for joint in joints]
    identity = {'joints': joint_values}
    control = config.get('control')
    control_values = {}
    if control is not None:
        action_clip = _number(control['action_clip'], f'{case} action clip', positive=True)
        soft_clip = control.get('action_soft_clip')
        if soft_clip is not None:
            soft_clip = _number(soft_clip, f'{case} action soft clip', minimum=0)
            if soft_clip >= action_clip:
                raise ValueError(f'{case} action soft clip must be smaller than the hard clip.')
        for flag in ('clip_joint_targets', 'log_action_limits', 'mirror_check_joint_targets'):
            if type(control[flag]) is not bool:
                raise ValueError(f'{case} {flag} must be a boolean.')
        control_values = dict(
            action_clip=action_clip, action_soft_clip=soft_clip, clip_joint_targets=control['clip_joint_targets'],
            mirror_check_joint_targets=control['mirror_check_joint_targets'],
            action_smoothing_reference_rad=_number(control['action_smoothing_reference_rad'],
                                                   f'{case} action_smoothing_reference_rad', positive=True),
            action_noise_std_rad=_number(control['action_noise_std_rad'], f'{case} action_noise_std_rad', minimum=0),
        )
        identity['control'] = control_values
        control_values = dict(control_values, log_action_limits=control['log_action_limits'])
    dr_config = config.get('domain_randomization', {})
    dr_values = {}
    armature_scale = None
    scale = dr_config.get('startup_armature_scale')
    if scale is not None:
        label = f'{case} startup_armature_scale'
        lo, hi = _pair(scale, label, positive=True)
        if not lo < hi:
            raise ValueError(f'{label} bounds must be in increasing order.')
        armature_scale = (lo, hi)
    for key in ('kp_scale_range', 'kd_scale_range', 'joint_friction_range', 'mass_segment_range', 'push_interval_s'):
        if key in dr_config:
            lo, hi = _pair(dr_config[key], f'{case} {key}', positive=True)
            if not lo < hi:
                raise ValueError(f'{case} {key} bounds must be in increasing order.')
            dr_values[key] = (lo, hi)
    if ('kp_scale_range' in dr_values) != ('kd_scale_range' in dr_values):
        raise ValueError(f'{case} must configure both kp_scale_range and kd_scale_range for PD randomization.')
    if 'push_interval_s' in dr_values:
        velocity = dr_config['push_velocity']
        if not isinstance(velocity, list) or len(velocity) != 6:
            raise ValueError(f'{case} push_velocity must give six half-ranges.')
        dr_values['push_velocity'] = tuple(_number(v, f'{case} push_velocity', minimum=0) for v in velocity)
    if 'target_delay_steps' in dr_config:
        delay = dr_config['target_delay_steps']
        if type(delay) is not int or delay < 0:
            raise ValueError(f'{case} target_delay_steps must be a nonnegative integer.')
        dr_values['target_delay_steps'] = delay
    if 'training_dr_curriculum' in dr_config:
        stages = dr_config['training_dr_curriculum']
        if (not isinstance(stages, list) or len(stages) != 3 or any(type(v) is not int for v in stages)
                or not 0 <= stages[0] <= stages[1] or stages[2] <= 0):
            raise ValueError(f'{case} training_dr_curriculum requires ordered nonnegative starts and a positive ramp.')
        dr_values['training_dr_curriculum'] = tuple(stages)
    if armature_scale is not None or dr_values:
        identity['domain_randomization'] = dict(dr_values)
        if armature_scale is not None:
            identity['domain_randomization']['startup_armature_scale'] = armature_scale
    contact = _contact_parameters(case)
    if contact:
        identity['contact'] = contact
    reward_bodies = ('head_pitch_link',) if HEAD_ACTUATORS else ()
    reward_weights = None
    reward_config = config.get('reward_extra_body_weights')
    if reward_config is not None:
        if not isinstance(reward_config, dict) or any(not name or name in TRACKED for name in reward_config):
            raise ValueError(f'{case} reward_extra_body_weights must map additional body names to weights.')
        reward_bodies = tuple(reward_config)
        reward_weights = tuple(_number(reward_config[name], f'{case} reward weight for {name}', positive=True)
                               for name in reward_bodies)
        identity['reward_extra_body_weights'] = dict(zip(reward_bodies, reward_weights, strict=True))
    # Historical checkpoints identify the joint table without enclosing settings.
    serialized = json.dumps(identity if len(identity) > 1 else joint_values, sort_keys=True, separators=(',', ':'))
    case_sha256 = hashlib.sha256(serialized.encode()).hexdigest()
    mirror_joints = tuple(
        (n.replace('_l_', '_SIDE_').replace('_r_', '_l_').replace('_SIDE_', '_r_'),
         -1. if ('_roll_' in n or '_yaw_' in n) else 1.) for n in NAMES
    )
    return RobotSpec(
        name='dex', mjcf_path=str(XML), joint_names=NAMES, tracked_bodies=TRACKED,
        default_joint_pos={joint.name: joint.q0 for joint in joints},
        action_scale={joint.name: joint.action_scale for joint in joints},
        head_speed_limits={n: float(MANIFEST['joint_limits'][n]['velocity']) for n in HEAD_ACTUATORS},
        reward_extra_bodies=reward_bodies, reward_extra_body_weights=reward_weights,
        com_body='waist_pitch_link', com_range=((-0.01, .01), (-.01, .01), (-.01, .01)),
        robot_cfg=partial(get_robot_cfg, case),
        motion_dir=str(ROOT / ('data/dex31/training/motions' if HEAD_ACTUATORS else 'data/bones_seed/processed/motions')),
        motion_glob='*.npz', load_motion=load_dex_npz, njmax=1000, nconmax=256,
        feet=('ankle_roll_l_link', 'ankle_roll_r_link'), contact_z=.06, mirror_joints=mirror_joints,
        dr=DomainRandCfg(
            friction_range=contact.get('training_sliding_friction', (.7, 1.2)), joint_offset={'.*': .005},
            nominal_sliding_friction=contact.get('nominal_sliding_friction', 1.0), ground_geom=contact.get('terrain_geom'),
            contact_softness_range=contact.get('training_foot_timeconst'),
            contact_softness_geoms=FOOT_CAPSULES if 'training_foot_timeconst' in contact else (),
            armature_range=armature_scale, armature_at_startup=armature_scale is not None,
            reset_pos=(.02, .02, .005), reset_rot=(.05, .05, .1), reset_lin_vel=(.15, .15, .05),
            reset_ang_vel=(.15, .15, .2), reset_joint_pos=.03, **dr_values,
        ),
        case=case, case_sha256=case_sha256, **control_values,
    )


def __getattr__(name: str):
    if name == 'SPEC':
        return make_robot()
    raise AttributeError(name)
