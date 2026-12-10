"""Export one shared actor and separate reference files; CPU-only preparation."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import os
import shutil

import mujoco
import numpy as np
import torch
import blinkmimic.networks as networks
from blinkmimic.control import project_action
from blinkmimic.networks import Policy, check_policy_reference_action, policy_kwargs
from blinkmimic.robot import get_checkpoint_robot, get_robot
from blinkmimic.kinematics import Kinematics
from blinkmimic.motion import MotionLib, CONTROL_DT
from blinkmimic.mdp import obs_dim
from blinkmimic.dex import BASELINE_CASE
from blinkmimic.dex.dex_constants import MANIFEST, joint_parameters, load_dex_npz
from dex_mimic.common import atomic
from dex_mimic.paths import ASSETS

FEATURE_CONTRACT = 'dex-instanttrack-goal-v1-50hz-wxyz-row6d'


class _ProjectedActor(torch.nn.Module):
    def __init__(self, actor, robot, kinematics):
        super().__init__()
        self.actor = actor
        self.action_clip = robot.action_clip
        self.register_buffer('q0', torch.tensor(robot.default_joint_pos_list(), dtype=torch.float32))
        self.register_buffer('alpha', torch.tensor(robot.action_scale_list(), dtype=torch.float32))
        self.register_buffer('q_lo', kinematics.q_lo)
        self.register_buffer('q_hi', kinematics.q_hi)

    def forward(self, obs_history, goal):
        executed_action, _ = project_action(
            self.actor(obs_history, goal), self.q0, self.alpha,
            self.q_lo, self.q_hi, self.action_clip,
        )
        return executed_action


def _validate_compiled_drives(model, parameters, joint_ids, position_bounds=None):
    if position_bounds is not None:
        matches_bounds = np.isclose(model.jnt_range[joint_ids], position_bounds, rtol=1e-7, atol=1e-9).all(axis=1)
        valid = model.jnt_limited[joint_ids] & matches_bounds
        if not valid.all():
            names = ', '.join(joint.name for joint, ok in zip(parameters, valid, strict=True) if not ok)
            raise ValueError(f'Compiled position limits do not match the ONNX target bounds for {names}')

    joint_transmission = model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT
    actuator_joints = model.actuator_trnid[:, 0]
    for index, (joint, jid) in enumerate(zip(parameters, joint_ids, strict=True)):
        actuators = np.flatnonzero(joint_transmission & (actuator_joints == jid))
        if actuators.size != 1:
            raise ValueError(f'Expected one direct actuator for compiled joint {joint.name}')
        aid = actuators[0]
        effort_range = (-joint.effort_limit, joint.effort_limit)
        if (not model.jnt_actfrclimited[jid] or not model.actuator_forcelimited[aid]
                or not np.allclose(model.jnt_actfrcrange[jid], effort_range, rtol=1e-7, atol=1e-9)
                or not np.allclose(model.actuator_forcerange[aid], effort_range, rtol=1e-7, atol=1e-9)):
            raise ValueError(f'Compiled force limits for {joint.name} must be {effort_range} N·m')
        if not np.array_equal(model.actuator_gear[aid], [1., 0., 0., 0., 0., 0.]):
            raise ValueError(f'Expected a unit actuator gear for compiled joint {joint.name}')
        if position_bounds is not None and model.actuator_ctrllimited[aid]:
            low, high = model.actuator_ctrlrange[aid]
            q_lo, q_hi = position_bounds[index]
            if ((low > q_lo and not np.isclose(low, q_lo, rtol=1e-7, atol=1e-9))
                    or (high < q_hi and not np.isclose(high, q_hi, rtol=1e-7, atol=1e-9))):
                raise ValueError(f'Compiled actuator control range is narrower than the ONNX target bounds for {joint.name}')
        if (model.actuator_dyntype[aid] != mujoco.mjtDyn.mjDYN_NONE
                or model.actuator_gaintype[aid] != mujoco.mjtGain.mjGAIN_FIXED
                or model.actuator_biastype[aid] != mujoco.mjtBias.mjBIAS_AFFINE
                or not np.isclose(model.actuator_gainprm[aid, 0], joint.kp, rtol=1e-7, atol=1e-9)
                or not np.allclose(model.actuator_biasprm[aid, :3], [0., -joint.kp, -joint.kd], rtol=1e-7, atol=1e-9)):
            raise ValueError(f'Compiled position actuator for {joint.name} must use Kp={joint.kp}, Kd={joint.kd}')


def _validate_compiled_model(model, parameters, robot_case, position_bounds=None):
    joint_ids = [model.joint('robot/' + joint.name).id for joint in parameters]
    dofs = model.jnt_dofadr[joint_ids]
    damping = model.dof_damping[dofs]
    if damping.ndim > 1:
        damping = damping[:, 0]
    for name, compiled in (('armature', model.dof_armature[dofs]),
                           ('frictionloss', model.dof_frictionloss[dofs]),
                           ('viscous_damping', damping)):
        expected = [getattr(joint, name) for joint in parameters]
        if not np.allclose(compiled, expected, rtol=1e-7, atol=1e-9):
            raise ValueError(f'Compiled {name} does not match robot case {robot_case!r}')
    if robot_case != BASELINE_CASE:
        _validate_compiled_drives(model, parameters, joint_ids, position_bounds)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_motion(source, output, goal_frames):
    if goal_frames <= 0:
        raise ValueError('goal_frames must be positive')
    start = time.monotonic()
    robot = get_robot('dex')
    kin = Kinematics(robot, 'cpu')
    motion = MotionLib([source], kin, 'cpu', partial(load_dex_npz, allow_evaluation=True))
    f = torch.arange(motion.num_frames)
    arrays = {k: getattr(motion, k).numpy() for k in
              ('root_p', 'root_R', 'root_v', 'root_w', 'q', 'qd', 'body_p', 'body_R')}
    arrays['goal'] = motion.goal(f, goal_frames).numpy()
    metadata = {'feature_contract': FEATURE_CONTRACT, 'source': Path(source).name,
                'source_sha256': sha(source), 'model_sha256': MANIFEST['model_sha256'],
                'joint_names': list(robot.joint_names), 'tracked_bodies': list(robot.tracked_bodies),
                'goal_frames': goal_frames, 'control_dt': CONTROL_DT,
                'num_frames': motion.num_frames}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays, metadata=json.dumps(metadata))
    print('REFERENCE_READY', json.dumps(dict(metadata, preparation_wall_seconds=time.monotonic() - start)), flush=True)


def prepare_evaluation(sources, output, goal_frames):
    from dex_mimic.data.retarget_import import import_evaluation_npz
    from dex_mimic.evaluation.three_tests import DEX31_PREPROCESSING

    names = [name for name, _ in sources]
    if not names or len(set(names)) != len(names) or any(not n.replace('_', '').replace('-', '').isalnum() for n in names):
        raise ValueError('Expected at least one evaluation case with a valid, unique name')
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.dex31-eval-', dir=output.parent) as tmp:
        release = Path(tmp) / 'suite'
        (release / 'motions').mkdir(parents=True)
        cases, references = {}, {}
        for name, source in sources:
            motion = release / 'motions' / (name + '.npz')
            reference = release / 'references' / (name + '.npz')
            provenance = import_evaluation_npz(source, motion)
            prepare_motion(motion, reference, goal_frames)
            references[name] = dict(reference=str(reference.relative_to(release)),
                                    reference_sha256=sha(reference), evaluation_only=True, training_member=None)
            cases[name] = dict(motion=str(motion.relative_to(release)), motion_sha256=sha(motion),
                               **references[name], source_filename=Path(source).name, **provenance)
        atomic(release / 'manifest.json', dict(reference_preprocessing=DEX31_PREPROCESSING,
               model_sha256=MANIFEST['model_sha256'], joint_names=MANIFEST['joint_names'],
               source_kind='user_supplied_evaluation_npz', training_eligible=False, cases=cases))
        atomic(release / 'suite.json', dict(evaluation_profile='jump_tracking_v2',
               reference_preprocessing=DEX31_PREPROCESSING, model_sha256=MANIFEST['model_sha256'],
               references=references))
        release.rename(output)


def export(checkpoint, output, actor="ema"):
    import onnx
    import onnxruntime as ort
    from mjlab.scene import Scene
    from blinkmimic.env import make_scene_cfg, make_sim

    output = Path(output)
    torch.manual_seed(731)
    ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
    a = ck['args']
    os.environ['DEX_ROOT_FEEDBACK']='1' if a.get('root_feedback',False) else '0'
    assert a['robot'] == 'dex'
    robot = get_checkpoint_robot(a)
    parameters = joint_parameters(robot.case)
    if robot.head_speed_limits and (a.get('model_sha256') != MANIFEST['model_sha256']
            or a.get('joint_names') != list(robot.joint_names)):
        raise ValueError('Checkpoint model or joint order does not match the 31-axis profile')
    notices = tuple(ASSETS / name for name in ('LICENSE', 'CHANGES.md'))
    for notice in notices:
        if not notice.is_file():
            raise FileNotFoundError(f'Missing robot asset notice: {notice}')
    K, H, O = a['goal_frames'], a['hist'], obs_dim(robot.num_joints)
    G = K * (15 + 2 * robot.num_joints)
    widths = lambda key: tuple(map(int, a[key].split(',')))
    networks.AMP_DTYPE = None
    pi = Policy(O, G, robot.num_joints, hist=H, enc_hidden=widths('enc_hidden'),
                dec_hidden=widths('dec_hidden'), **policy_kwargs(a,robot)).eval()
    field='pi_live' if actor=='live' else 'pi'
    if field not in ck:raise ValueError('Checkpoint does not contain requested actor: '+actor)
    pi.load_state_dict(ck[field])
    check_policy_reference_action(pi, robot)
    exported_actor = (_ProjectedActor(pi, robot, Kinematics(robot, 'cpu')).eval()
                      if robot.clip_joint_targets else pi)
    position_bounds = (torch.stack((exported_actor.q_lo, exported_actor.q_hi), dim=-1).numpy()
                       if robot.clip_joint_targets else None)

    def compile_model():
        model = Scene(make_scene_cfg(robot, 1), device='cpu').compile()
        make_sim(robot).mujoco.apply(model)
        _validate_compiled_model(model, parameters, robot.case, position_bounds)
        return model

    model = None
    if robot.case != BASELINE_CASE:
        # Preflight the new case before writing any output, preserving the export sample RNG.
        with torch.random.fork_rng(devices=[]):
            model = compile_model()
    output.mkdir(parents=True, exist_ok=False)
    # The graph has no motion table. The same weights accept any compatible reference.
    path = output / 'policy.onnx'
    torch.onnx.export(exported_actor, (torch.zeros(1, H, O), torch.zeros(1, G)), str(path),
                      input_names=['obs_history', 'goal'], output_names=['actions'],
                      opset_version=18, dynamo=False)
    onnx.checker.check_model(onnx.load(path))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
    errors, timings = [], []
    with torch.no_grad():
        for _ in range(64):
            o = torch.zeros(1,H,O)
            o[...,:pi.base_obs_dim] = pi.obs_norm.mean + pi.obs_norm.std() * torch.randn(1,H,pi.base_obs_dim)
            if pi.root_feedback:o[...,-3:] = torch.randn(1,H,3)
            g = pi.goal_norm.mean + pi.goal_norm.std() * torch.randn(1, G)
            expected = exported_actor(o, g).numpy()
            start = time.perf_counter()
            actual = session.run(None, {'obs_history': o.numpy(), 'goal': g.numpy()})[0]
            timings.append((time.perf_counter() - start) * 1000)
            errors.append(float(np.max(np.abs(actual - expected))))
    if not np.isfinite(errors).all() or max(errors) > 1e-3:
        raise AssertionError(f'ONNX action mismatch: {max(errors)}')
    if model is None:
        model = compile_model()
    # Match DomainRandomizer.startup(eval_mode=True), including the ground.
    nominal_sliding_friction = robot.dr.nominal_sliding_friction
    model.geom_friction[:, 0] = nominal_sliding_friction
    mujoco.mj_saveModel(model, str(output / 'model.mjb'))
    asset_notices = output / 'robot_assets'
    asset_notices.mkdir()
    for notice in notices:
        shutil.copyfile(notice, asset_notices / notice.name)
    contract = {'feature_contract': FEATURE_CONTRACT, 'robot': 'dex', 'actor':actor, 'engine':'dex-blinkmimic-v1',
                'root_feedback': bool(a.get('root_feedback',False)),
                'root_feedback_source': 'simulation_ground_truth' if a.get('root_feedback',False) else None,
                'motor_feedback_precision': 'float32_before_default_offset',
                'observation_contract': 'dex-refine-root-error-xyz-v1' if a.get('root_feedback',False) else 'dex-refine-proprio-v1',
                'checkpoint': Path(checkpoint).name, 'checkpoint_sha256': sha(checkpoint),
                'iteration': ck['iteration'], 'model_sha256': MANIFEST['model_sha256'],
                'policy_sha256': sha(path), 'compiled_model_sha256': sha(output / 'model.mjb'),
                'mujoco_version': mujoco.__version__, 'joint_names': list(robot.joint_names),
                'tracked_bodies': list(robot.tracked_bodies), 'default_q': robot.default_joint_pos_list(),
                'action_scale': robot.action_scale_list(), 'action_clip': robot.action_clip,
                'kp': [joint.kp for joint in parameters], 'kd': [joint.kd for joint in parameters],
                'effort_limits': [MANIFEST['joint_limits'][n]['effort'] for n in robot.joint_names],
                'history': H, 'obs_dim': O, 'goal_dim': G, 'goal_frames': K,
                'control_dt': CONTROL_DT, 'physics_dt': float(model.opt.timestep), 'decimation': 4,
                'nominal_sliding_friction': nominal_sliding_friction,
                'term_height': .25, 'term_tilt': .8,
                'observation': 'q-q0, qd, angular velocity in root frame, projected gravity, previous clipped action, (R_robot.T @ R_ref)[:, :2] flattened row-major',
                'history_order': 'oldest to newest', 'target': 'q0 + action_scale * clip(action,-20,20)',
                'acceptance': 'interface export only; no tracking or hardware acceptance implied'}
    # Preserve the contract layout used by existing baseline evaluation histories.
    if robot.case != BASELINE_CASE:
        contract.update(robot_case=robot.case, robot_case_sha256=robot.case_sha256,
                        effort_limits=[joint.effort_limit for joint in parameters],
                        armature=[joint.armature for joint in parameters],
                        frictionloss=[joint.frictionloss for joint in parameters],
                        viscous_damping=[joint.viscous_damping for joint in parameters])
    if robot.clip_joint_targets:
        contract.update(
            clip_joint_targets=True,
            action_soft_clip=robot.action_soft_clip,
            action_output='executed_target_normalized',
            action_history='executed_target_normalized',
            joint_pos_lower=exported_actor.q_lo.tolist(),
            joint_pos_upper=exported_actor.q_hi.tolist(),
            observation='q-q0, qd, angular velocity in root frame, projected gravity, previous executed normalized action, (R_robot.T @ R_ref)[:, :2] flattened row-major',
            target='clip(q0 + action_scale * actions, joint_pos_lower, joint_pos_upper)',
        )
    if robot.head_speed_limits:
        contract['position_target_contract'] = 'shared-joint-pd-target-v1'
        contract['head_limits'] = {n: {k: float(MANIFEST['joint_limits'][n][k]) for k in ('lower', 'upper', 'velocity')}
                                   for n in robot.head_speed_limits}
    (output / 'contract.json').write_text(json.dumps(contract, indent=2))
    report = {'robot_case': robot.case, 'robot_case_sha256': robot.case_sha256,
              'max_abs_action_error': max(errors), 'samples': len(errors),
              'inference_median_ms': float(np.median(timings)),
              'inference_p95_ms': float(np.percentile(timings, 95)), 'status': 'passed'}
    if robot.case != BASELINE_CASE:
        report['compiled_drives_verified'] = len(parameters)
    (output / 'export_check.json').write_text(json.dumps(report, indent=2))
    print('EXPORT_READY', json.dumps(report), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)
    ex = sub.add_parser('export'); ex.add_argument('--checkpoint', required=True); ex.add_argument('--out', required=True)
    ex.add_argument('--actor',choices=['ema','live'],default='ema')
    mo = sub.add_parser('motion'); mo.add_argument('--source', required=True); mo.add_argument('--out', required=True); mo.add_argument('--goal-frames', type=int, default=10)
    ev = sub.add_parser('eval-motion', help='Build a local 31-axis evaluation suite from converted NPZ inputs')
    ev.add_argument('--motion', nargs=2, action='append', required=True, metavar=('CASE', 'NPZ'))
    ev.add_argument('--out', required=True)
    ev.add_argument('--goal-frames', type=int, default=10)
    a = p.parse_args()
    if a.command == 'export':
        export(a.checkpoint, a.out, a.actor)
    elif a.command == 'motion':
        prepare_motion(a.source, a.out, a.goal_frames)
    else:
        prepare_evaluation(a.motion, a.out, a.goal_frames)
