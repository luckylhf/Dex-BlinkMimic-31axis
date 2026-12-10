import json
import unittest

from dex_mimic.deployment.motor_layout import motor_layout
from dex_mimic.evaluation.evaluate import history_identity
from dex_mimic.paths import ASSETS


class MotorLayoutTests(unittest.TestCase):
    def test_dex31_ros_wire_order_and_reverse_lookup(self):
        joints = json.loads((ASSETS / 'model.json').read_text())['joint_names']
        groups, ids, motor_to_index = motor_layout(joints)
        self.assertEqual(ids, [51, 52, 53, 54, 55, 56, 61, 62, 63, 64, 65, 66,
                               33, 32, 31, 1, 2, 11, 12, 13, 14, 15, 16, 17,
                               21, 22, 23, 24, 25, 26, 27])
        self.assertEqual(groups['head'], [1, 2])
        self.assertEqual(joints[motor_to_index[1]], 'head_yaw_joint')
        self.assertEqual(joints[motor_to_index[2]], 'head_pitch_joint')
        self.assertNotIn(3, motor_to_index)
        contract = dict(joint_names=joints, model_sha256='model', compiled_model_sha256='compiled')
        identity = history_identity(contract, {}, 'jump_tracking_v2', 'ros', 0)
        self.assertEqual(identity['ros_motor_ids']['head_yaw_joint'], 1)

    def test_legacy29_does_not_assign_head_motors(self):
        joints = json.loads((ASSETS / 'model.json').read_text())['joint_names']
        joints = [joint for joint in joints if not joint.startswith('head_')]
        groups, ids, _ = motor_layout(joints)
        self.assertNotIn('head', groups)
        self.assertEqual(len(ids), 29)
