import argparse
import io
import os
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

from blinkmimic.train_options import add_reward_arguments, resolve_reference_aware_joint_limits
from dex_mimic.blink_train import recipe_args


class TrainingOptionsTest(unittest.TestCase):
    def setUp(self):
        self.parser = argparse.ArgumentParser()
        add_reward_arguments(self.parser)
        self.parser.add_argument("--root_feedback", action="store_true")

    def test_default_and_checkpoint_precedence(self):
        requested = self.parser.parse_args([]).reference_aware_joint_limits
        self.assertIsNone(requested)
        self.assertTrue(resolve_reference_aware_joint_limits(requested, robot_case="v_fulltuning_Loong"))
        self.assertFalse(resolve_reference_aware_joint_limits(requested, robot_case="v_baseline_54k"))
        for saved, expected in (({}, False), ({"reference_aware_joint_limits": True}, True),
                                ({"reference_aware_joint_limits": False}, False)):
            with self.subTest(saved=saved):
                self.assertEqual(resolve_reference_aware_joint_limits(
                    requested, robot_case="v_fulltuning_Loong", checkpoint_args=saved,
                ), expected)

    def test_recipe_false_and_command_line_overrides(self):
        config = {"reference_aware_joint_limits": False, "root_feedback": False}
        argv = recipe_args(config)
        self.assertEqual(argv, ["--no-reference_aware_joint_limits"])
        args = self.parser.parse_args(argv)
        self.assertFalse(resolve_reference_aware_joint_limits(
            args.reference_aware_joint_limits, checkpoint_args={"reference_aware_joint_limits": True},
        ))
        self.assertTrue(self.parser.parse_args([*argv, "--reference-aware-joint-limits"]).reference_aware_joint_limits)

        argv = recipe_args({"reference-aware-joint-limits": True})
        self.assertFalse(self.parser.parse_args([*argv, "--no-reference-aware-joint-limits"]).reference_aware_joint_limits)

    def test_resume_requires_new_iterations_before_run_directory_creation(self):
        torch = Mock()
        torch.load.return_value = {"iteration": 54000}
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "run"
            for target in (3500, 54000):
                argv = ["blinkmimic.train", "--resume", "last.pt", "--iterations", str(target), "--log_dir", str(log_dir)]
                stderr = io.StringIO()
                with (
                    self.subTest(target=target),
                    patch.object(sys, "argv", argv),
                    patch.dict(sys.modules, {"torch": torch}),
                    patch.dict(os.environ),
                    redirect_stderr(stderr),
                    self.assertRaises(SystemExit) as error,
                ):
                    runpy.run_module("blinkmimic.train", run_name="__main__")
                self.assertEqual(error.exception.code, 2)
                self.assertIn(f"--iterations ({target}) must exceed checkpoint iteration (54000)", stderr.getvalue())
                self.assertFalse(log_dir.exists())
        torch.load.assert_called_with("last.pt", map_location="cpu", weights_only=True)


if __name__ == "__main__":
    unittest.main()
