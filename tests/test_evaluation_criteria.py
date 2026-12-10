"""Regression tests for jump stops and head tracking quality."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from dex_mimic.evaluation.criteria import assess, summarize
from dex_mimic.evaluation.evaluate import better, history_identity, metric, validate_history


class JumpCriteriaTests(unittest.TestCase):
    def row(self, height, tilt=0., profile='jump_tracking_v2'):
        return dict(assess(height, tilt, .25, .8, profile), height_error_m=height)

    def test_recorded_dance_girl_jump_continues(self):
        row = self.row(abs(1.0862011752 - 1.3477020264))
        self.assertTrue(row['height_violation'])
        self.assertFalse(row['failed'])
        self.assertIsNone(row['termination_reason'])
        self.assertTrue(self.row(.2615008512, profile='strict_v1')['failed'])

    def test_height_mismatch_can_recover_and_complete_without_passing_tracking(self):
        result = summarize([self.row(.1), self.row(.3), self.row(.02)], 3, .02)
        self.assertTrue(result['completed'])
        self.assertFalse(result['failed'])
        self.assertFalse(result['tracking_criteria_passed'])
        self.assertEqual(result['outcome'], 'completed_with_tracking_deviation')
        self.assertEqual(result['height_violation_seconds'], .02)
        self.assertIsNone(result['physical_fall_detected'])

    def test_tilt_guard_remains_and_is_not_a_confirmed_fall(self):
        row = self.row(.01, .81)
        result = summarize([row], 100, .02)
        self.assertTrue(result['failed'])
        self.assertFalse(result['completed'])
        self.assertEqual(result['outcome'], 'tilt_tracking_termination')
        self.assertIsNone(result['physical_fall_detected'])

    def test_threshold_and_step_limit(self):
        self.assertFalse(self.row(.25, .8)['failed'])
        self.assertEqual(summarize([self.row(.1)], 2, .02)['outcome'], 'step_limit')
        with self.assertRaises(ValueError):
            self.row(.1, profile='typo')


class HeadTrackingCriteriaTests(unittest.TestCase):
    yaw, pitch = 'head_yaw_joint', 'head_pitch_joint'

    def make_result(self, yaw=(.10, .5), pitch=(.04, 1.), body_error=.03, height=.01):
        def joint_errors(pair):
            return dict(position_error_rad=pair[0], velocity_error_rad_s=pair[1])

        row = dict(assess(height, 0., .25, .8, 'jump_tracking_v2'),
                   height_error_m=height, body_global_rmse_m=body_error, root_error_m=.12,
                   head={self.yaw: joint_errors(yaw), self.pitch: joint_errors(pitch)})
        report = summarize([row, row], 2, .02, head_joints=(self.yaw, self.pitch))
        return metric(dict(report, metrics=[row, row], elapsed_seconds=.04))

    def test_head_position_and_speed_each_gate_tracking_without_stopping_playback(self):
        self.assertTrue(self.make_result(yaw=(.20, 2.))['tracking_criteria_passed'])
        with self.subTest(joint=self.yaw):
            yaw = self.make_result(yaw=(.21, .5))
            self.assertTrue(yaw['completed'])
            self.assertTrue(yaw['body_tracking_passed'])
            self.assertFalse(yaw['head_tracking_passed'])
            self.assertFalse(yaw['tracking_criteria_passed'])
            self.assertEqual(yaw['outcome'], 'completed_with_tracking_deviation')
        with self.subTest(joint=self.pitch):
            pitch = self.make_result(pitch=(.04, 2.01))
            self.assertFalse(pitch['head_tracking_passed'])
            self.assertAlmostEqual(pitch['head_rmse'][self.pitch]['velocity_error_rad_s'], 2.01)
        self.assertFalse(self.make_result(height=.3)['tracking_criteria_passed'])

    def test_ranking_uses_head_acceptance_and_then_normalized_error(self):
        good = self.make_result()
        bad = self.make_result(yaw=(1.50, .5), body_error=.001)
        worse_passing = self.make_result(pitch=(.18, 1.), body_error=.001)
        self.assertTrue(better(good, bad))
        self.assertFalse(better(bad, good))
        self.assertTrue(better(good, worse_passing))
        self.assertTrue(better(good, dict(good, completed=False, elapsed_seconds=.02)))

    def test_head_policy_is_part_of_history_identity(self):
        contract = dict(model_sha256='model', compiled_model_sha256='compiled')
        legacy = history_identity(contract, {}, 'jump_tracking_v2', 'native', 0)
        contract['head_limits'] = {self.yaw: {}, self.pitch: {}}
        identity = history_identity(contract, {}, 'jump_tracking_v2', 'native', 0)
        self.assertNotIn('head_tracking_policy', legacy)
        self.assertEqual(identity['head_tracking_policy'], self.make_result()['head_tracking_policy'])


class HistoryCaseTests(unittest.TestCase):
    def test_saved_history_accepts_renamed_case_only_with_same_parameters(self):
        contract = dict(model_sha256='model', compiled_model_sha256='compiled',
                        robot_case='v_fulltuning_Loong', robot_case_sha256='params')
        identity = history_identity(contract, {}, 'jump_tracking_v2', 'native', 0)
        for old_name in ('guochuang_50k', 'v_fulltuning_50k'):
            with self.subTest(old_name=old_name), TemporaryDirectory() as directory:
                previous = dict(identity, control_contract=dict(identity['control_contract'], robot_case=old_name))
                path = Path(directory) / 'identity.json'
                path.write_text(json.dumps(previous))
                validate_history(directory, identity)
                previous['control_contract']['robot_case_sha256'] = 'different'
                path.write_text(json.dumps(previous))
                with self.assertRaisesRegex(ValueError, 'History physics/control/protocol mismatch'):
                    validate_history(directory, identity)


if __name__ == '__main__':
    unittest.main()
