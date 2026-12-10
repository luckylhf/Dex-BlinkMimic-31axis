from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from blinkmimic.control import project_action
from blinkmimic.dex.dex_constants import get_spec, joint_parameters
from blinkmimic.dr import XiLayout
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, RewardCfg, inv_dim
from blinkmimic.motion import GOAL_Q_OFFSET
from blinkmimic.networks import Policy, check_policy_reference_action, policy_kwargs
from blinkmimic.robot import get_checkpoint_robot, get_robot


def test_fulltuning_case_parameters():
    robot = get_robot("dex")
    assert robot.case == "v_fulltuning_Loong"
    assert (robot.action_soft_clip, robot.action_clip) == (15, 20)
    assert robot.clip_joint_targets and robot.log_action_limits
    assert robot.mirror_check_joint_targets
    assert (robot.action_smoothing_reference_rad, robot.action_noise_std_rad) == (0.25, 0.025)
    assert (robot.dr.ground_geom, robot.dr.friction_range, robot.dr.nominal_sliding_friction) == ('terrain', (0.6, 1.6), 1.0)
    assert robot.dr.contact_softness_range == (0.010, 0.015)
    assert len(robot.dr.contact_softness_geoms) == 14
    assert robot.dr.armature_range == (0.7, 1.3)
    assert robot.dr.armature_at_startup
    assert robot.dr.joint_friction_range == (0.001, 0.6)
    assert robot.dr.mass_segment_range == (0.85, 1.15)
    assert robot.dr.push_interval_s == (1.0, 5.0)
    assert robot.dr.target_delay_steps == 4
    assert robot.dr.training_dr_curriculum == (6000, 12000, 8000)
    assert robot.dr.kp_scale_range == robot.dr.kd_scale_range == (0.75, 1.25)
    assert robot.has_action_delay
    assert XiLayout(robot, "cpu").dim == 196
    joints = joint_parameters(robot.case)
    assert tuple(joint.name for joint in joints) == robot.joint_names
    assert len(joints) == 31
    assert {joint.frictionloss for joint in joints} == {0.3005}
    assert {joint.viscous_damping for joint in joints} == {0.3005}
    expected_armature = {
        "hip_pitch": 0.228591949,
        "hip_roll": 0.228591949,
        "hip_yaw": 0.167733009,
        "knee_pitch": 0.319057142,
        "ankle_pitch": 0.013878881,
        "ankle_roll": 0.013878881,
        "waist_yaw": 0.171857770,
        "waist_roll": 0.167733009,
        "waist_pitch": 0.167733009,
        "shoulder_pitch": 0.029724771,
        "shoulder_roll": 0.029724771,
        "shoulder_yaw": 0.023750443,
        "elbow_pitch": 0.023750443,
        "elbow_yaw": 0.005788523,
        "wrist_pitch": 0.005788523,
        "wrist_roll": 0.005788523,
        "head_yaw": 0.002,
        "head_pitch": 0.002,
    }
    for joint in joints:
        axis = joint.name.removesuffix("_joint").removesuffix("_l").removesuffix("_r")
        assert joint.armature == expected_armature[axis], joint.name
    assert robot.action_scale_list() == [0.5 * joint.effort_limit / joint.kp for joint in joints]

    by_name = {joint.name: joint for joint in joints}
    assert (by_name["hip_pitch_l_joint"].kp, by_name["hip_pitch_l_joint"].kd) == (900, 57)
    assert (by_name["ankle_roll_r_joint"].kp, by_name["ankle_roll_r_joint"].kd) == (55, 3.4)
    assert (by_name["wrist_pitch_l_joint"].kp, by_name["wrist_pitch_l_joint"].kd) == (35, 2.4)
    assert by_name["shoulder_roll_l_joint"].q0 == 0.3
    assert by_name["shoulder_roll_r_joint"].q0 == -0.3
    assert by_name["knee_pitch_l_joint"].q0 == 0.5
    for name in ("head_yaw_joint", "head_pitch_joint"):
        head = by_name[name]
        assert (head.kp, head.kd, head.q0, head.action_scale) == (25, 1, 0, 0.126)


def test_checkpoint_reconstructs_its_own_case():
    old_robot = get_checkpoint_robot({"robot": "dex"})
    assert old_robot.case == "v_baseline_54k"
    assert (old_robot.action_soft_clip, old_robot.action_clip) == (None, 20)
    assert not old_robot.clip_joint_targets and not old_robot.log_action_limits
    assert not old_robot.mirror_check_joint_targets
    assert old_robot.action_smoothing_reference_rad is None and old_robot.action_noise_std_rad is None
    assert old_robot.dr.armature_range is None
    assert old_robot.dr.contact_softness_range is None
    assert old_robot.dr.kp_scale_range is None and old_robot.dr.kd_scale_range is None
    assert old_robot.dr.joint_friction_range is None and old_robot.dr.mass_segment_range is None
    assert old_robot.dr.target_delay_steps == 0 and old_robot.dr.push_interval_s is None
    assert old_robot.case_sha256 == "e12c9307d09100e08d2bc2c4a31c2dc393673c985d9a4ba4585f485ed78347db"
    assert old_robot.action_scale_list() == [0.25] * 31
    old_head = next(joint for joint in joint_parameters(old_robot.case) if joint.name == "head_pitch_joint")
    assert old_head.armature == 0.01

    robot = get_robot("dex")
    args = {"robot": "dex", "robot_case": robot.case, "robot_case_sha256": robot.case_sha256}
    assert get_checkpoint_robot(args).case == robot.case
    with pytest.raises(ValueError, match="requested"):
        get_checkpoint_robot(args, "v_baseline_54k")
    with pytest.raises(ValueError, match="do not match the checkpoint"):
        get_checkpoint_robot({**args, "robot_case_sha256": "different"})


def test_target_angle_smoothing_uses_reset_target_and_equal_physical_changes():
    robot = get_robot("dex")
    q0 = torch.tensor(robot.default_joint_pos_list())
    alpha = torch.tensor(robot.action_scale_list())
    layout = XiLayout(robot, "cpu")
    mdp = MDP(Kinematics(robot, "cpu"), None, q0, layout.dim)
    old = get_robot("dex", "v_baseline_54k")
    old_mdp = MDP(Kinematics(old, "cpu"), None, torch.tensor(old.default_joint_pos_list()), XiLayout(old, "cpu").dim)
    hip = robot.joint_names.index("hip_pitch_l_joint")
    ankle = robot.joint_names.index("ankle_pitch_l_joint")
    assert alpha[hip] != alpha[ankle]

    xi = torch.zeros(2, layout.dim)
    xi[:, layout.slices["joint_offset"]] = 0.003
    origin = q0 + xi[:, layout.slices["joint_offset"]]
    a_prev = torch.zeros_like(origin)
    reset_q = origin + 0.04
    previous = mdp.previous_smoothing_action(a_prev, reset_q, xi, torch.tensor([0, 1]))
    expected_previous_target = torch.stack((reset_q[0], origin[1]))
    torch.testing.assert_close(origin + alpha * previous, expected_previous_target)
    current_target = expected_previous_target.clone()
    current_target[0, hip] += 0.05
    current_target[1, ankle] += 0.05
    current_action = (current_target - origin) / alpha
    baseline_action_delta = (current_target - expected_previous_target) / 0.25
    torch.testing.assert_close(mdp.action_rate(current_action, previous), torch.tensor([0.04, 0.04]))
    torch.testing.assert_close(mdp.action_rate(current_action, previous), old_mdp.action_rate(baseline_action_delta, a_prev))


@pytest.mark.parametrize(("case", "extra_bodies", "weights", "orientation_divisors"), [
    ("v_fulltuning_Loong", ("head_yaw_link", "head_pitch_link"), (0.25, 0.25), (29, 58)),
    ("v_baseline_54k", ("head_pitch_link",), None, (15, 15)),
])
def test_head_reward_weights_do_not_change_tracked_interface(case, extra_bodies, weights, orientation_divisors, monkeypatch):
    monkeypatch.setenv("DEX_ROOT_FEEDBACK", "0")
    robot = get_robot("dex", case)
    kin = Kinematics(robot, "cpu")
    layout = XiLayout(robot, "cpu")
    q0 = torch.tensor(robot.default_joint_pos_list())
    root_p = torch.zeros(1, 3)
    root_r = torch.eye(3).unsqueeze(0)
    ref = root_p, root_r, torch.zeros(1, 3), torch.zeros(1, 3), q0.unsqueeze(0), torch.zeros(1, robot.num_joints)

    def ref_state(frames):
        return tuple(value[frames] for value in ref)

    motion = SimpleNamespace(root_p=root_p, root_R=root_r, q=ref[4], ref_state=ref_state,
                             body_state=lambda frames: kin.forward(*ref_state(frames)))
    mdp = MDP(kin, motion, q0, layout.dim)
    frames = torch.zeros(3, dtype=torch.long)
    state = list(ref_state(frames))
    theta = 0.2
    state[4][1, robot.joint_names.index("head_yaw_joint")] += theta
    state[4][2, robot.joint_names.index("head_pitch_joint")] += theta
    action = torch.zeros(3, robot.num_joints)

    reward, terms = mdp.reward(state, frames, action, action, terms=True)

    assert robot.reward_extra_bodies == extra_bodies
    assert robot.reward_extra_body_weights == weights
    assert len(kin.tracked_idx) == 14
    assert tuple(kin.body_names[index] for index in kin.reward_idx) == (*robot.tracked_bodies, *extra_bodies)
    critic = mdp.critic_features(state, frames, torch.zeros(3, layout.dim))
    assert mdp.obs_dim == 105
    assert critic.shape == (3, inv_dim(31) + 31 + 3 * 14 + 3 + 6 + layout.dim)
    # In Loong, yaw rotates both head links while pitch rotates only the second.
    orientation = terms["e_body_ori"]
    expected_delta = torch.tensor([theta**2 / divisor for divisor in orientation_divisors])
    torch.testing.assert_close(orientation[1:] - orientation[0], expected_delta, rtol=0, atol=1e-6)
    assert bool((reward[1:] < reward[0]).all())


def test_reference_aware_joint_limits_follow_each_bounded_reference_frame():
    robot = get_robot("dex", "v_fulltuning_Loong")
    kin = Kinematics(robot, "cpu")
    q0 = torch.tensor(robot.default_joint_pos_list())
    left = robot.joint_names.index("shoulder_roll_l_joint")
    right = robot.joint_names.index("shoulder_roll_r_joint")
    frames = torch.arange(6)
    zeros = torch.zeros(6, 3)
    rotation = torch.eye(3).expand(6, -1, -1)
    ref_q = q0.repeat(6, 1)
    ref_q[:, left] = torch.deg2rad(torch.tensor([-8., -8., -11., -14., 1., 1.]))
    ref_q[2, left] = kin.q_lo[left]
    ref_q[-1, right] = torch.deg2rad(torch.tensor(8.))
    ref = zeros, rotation, zeros, zeros, ref_q, torch.zeros_like(ref_q)

    def ref_state(indices):
        return tuple(value[indices] for value in ref)

    motion = SimpleNamespace(root_p=zeros, root_R=rotation, q=ref_q, ref_state=ref_state)
    q = ref_q.clone()
    q[:, left] = torch.deg2rad(torch.tensor([-8., -9., -11., -12., -2., 1.]))
    q[2, left] = kin.q_lo[left]
    q[-1, right] = torch.deg2rad(torch.tensor(10.))
    q.requires_grad_()
    state = (*ref[:4], q, ref[5])
    action = torch.zeros_like(q)
    for enabled, expected in ((False, [7.1, 8.1, 10.1, 11.1, 1.1, 9.1]),
                              (True, [0., 1., 0., 1., 1.1, 2.])):
        mdp = MDP(kin, motion, q0, 0, cfg=RewardCfg(reference_aware_joint_limits=enabled))
        assert mdp.contact_z == robot.contact_z == 0.06
        _, terms = mdp.reward(state, frames, action, action, terms=True)
        penalty = terms["joint_limit"]
        torch.testing.assert_close(penalty, torch.deg2rad(torch.tensor(expected)))
    gradient, = torch.autograd.grad(penalty.sum(), q)
    torch.testing.assert_close(gradient[:, left], torch.tensor([0., -1., 0., -1., -1., 0.]))
    torch.testing.assert_close(gradient[-1, right], torch.tensor(1.))


def test_loong_foot_solref_only_overrides_all_fourteen_foot_capsules():
    baseline = get_spec().compile()
    loong = get_spec(foot_solref=(0.010, 1.0)).compile()
    overridden = [i for i in range(loong.ngeom) if (loong.geom_solref[i] != baseline.geom_solref[i]).any()]
    assert {loong.geom(i).name for i in overridden} == {
        f'ankle_roll_{side}_link_collision_{index}' for side in ('l', 'r') for index in range(7)
    }
    for i in overridden:
        assert tuple(loong.geom_solref[i]) == (0.010, 1.0)
        assert tuple(baseline.geom_solref[i]) == (0.005, 1.0)


@pytest.mark.parametrize(("old_name", "case"), [
    ("legacy", "v_baseline_54k"),
    ("guochuang_50k", "v_fulltuning_Loong"),
    ("v_fulltuning_50k", "v_fulltuning_Loong"),
])
def test_renamed_cases_accept_saved_names(old_name, case):
    robot = get_robot("dex", case)
    alias_robot = get_robot("dex", old_name)
    assert alias_robot.case == case
    assert alias_robot.case_sha256 == robot.case_sha256

    args = {"robot": "dex", "robot_case": old_name, "robot_case_sha256": robot.case_sha256}
    assert get_checkpoint_robot(args, case).case == case
    args["robot_case"] = case
    assert get_checkpoint_robot(args, old_name).case == case


def test_policy_reference_buffers_agree_with_case(monkeypatch):
    monkeypatch.setenv("DEX_ROOT_FEEDBACK", "0")
    robot = get_robot("dex")
    size = 15 + 2 * robot.num_joints
    policy = Policy(105, size, robot.num_joints, hist=1, enc_hidden=(8,), dec_hidden=(8,),
                    **policy_kwargs({"pi_ref_skip": True}, robot))
    check_policy_reference_action(policy, robot)
    with torch.no_grad():
        policy.dec[-1].weight.zero_()
        policy.dec[-1].bias.zero_()
        goal = torch.zeros(1, size)
        goal[:, GOAL_Q_OFFSET:GOAL_Q_OFFSET + robot.num_joints] = 0.1
        action = policy(torch.zeros(1, 1, 105), goal)
        reconstructed = policy.ref_q0 + action * policy.ref_alpha
        torch.testing.assert_close(reconstructed, torch.full_like(action, 0.1))
        raw = torch.tensor([[-40.0, -18.0, 15.0, 18.0, 40.0]])
        goal[:, GOAL_Q_OFFSET:GOAL_Q_OFFSET + 5] = policy.ref_q0[:5] + raw * policy.ref_alpha[:5]
        action = policy(torch.zeros(1, 1, 105), goal)[:, :5]
        expected = torch.tensor([[-19.999546, -17.685247, 15.0, 17.685247, 19.999546]])
        torch.testing.assert_close(action, expected)
    with pytest.raises(ValueError, match="ref_q0"):
        check_policy_reference_action(policy, get_robot("dex", "v_baseline_54k"))


def test_project_action_limits_position_and_recovers_executed_action():
    q0 = torch.tensor([-0.25, 0., 0.25, 0.])
    offset = torch.tensor([[0.005, -0.005, 0.005, -0.005],
                           [-0.005, 0.005, -0.005, 0.005]])
    alpha = torch.tensor([0.5, 0.5, 0.05, 0.25])
    q_lo = torch.tensor([-1.2, -0.5, -3., -1.])
    q_hi = torch.tensor([0.5, 0.5, 3., 1.])
    action = torch.tensor([[-100., 100., 100., 0.5], [100., -100., -100., -0.5]])

    executed, target = project_action(action, q0, alpha, q_lo, q_hi, 20., offset)

    expected = torch.tensor([[-1.2, 0.5, 1.255, 0.120], [0.5, -0.5, -0.755, -0.120]])
    torch.testing.assert_close(target, expected)
    torch.testing.assert_close(executed[:, 2:], torch.tensor([[20., 0.5], [-20., -0.5]]))
    torch.testing.assert_close(q0 + offset + alpha * executed, expected)
