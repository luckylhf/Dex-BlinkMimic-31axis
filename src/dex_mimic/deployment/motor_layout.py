"""Joint-to-motor mapping for the Dex bodyctrl_msgs ROS protocol."""

GROUP_IDS = {'leg': list(range(51,57))+list(range(61,67)), 'waist':[33,32,31],
             'arm':list(range(11,18))+list(range(21,28))}
EXPECTED_NAMES = [f'{joint}_{side}_joint' for side in ('l','r')
                  for joint in ('hip_pitch','hip_roll','hip_yaw','knee_pitch','ankle_pitch','ankle_roll')]
EXPECTED_NAMES += ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']
EXPECTED_NAMES += [f'{joint}_{side}_joint' for side in ('l','r')
                  for joint in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow_pitch','elbow_yaw','wrist_pitch','wrist_roll')]
MOTOR_BY_JOINT = dict(zip(EXPECTED_NAMES, GROUP_IDS['leg']+GROUP_IDS['waist']+GROUP_IDS['arm']))
HEAD_MOTORS = {'head_yaw_joint': 1, 'head_pitch_joint': 2}


def motor_layout(names):
    motors = MOTOR_BY_JOINT
    groups = GROUP_IDS
    if set(names) == MOTOR_BY_JOINT.keys() | HEAD_MOTORS.keys():
        motors = {**motors, **HEAD_MOTORS}
        groups = {**groups, 'head': list(HEAD_MOTORS.values())}
    if len(names) != len(motors) or set(names) != motors.keys():
        raise ValueError('Dex simulation motor joint set mismatch')
    ids = [motors[name] for name in names]
    return groups, ids, {motor: i for i, motor in enumerate(ids)}
