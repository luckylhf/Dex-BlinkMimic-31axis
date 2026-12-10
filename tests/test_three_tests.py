"""Validate 31-axis evaluation inputs before exporting the policy."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from dex_mimic.common import sha
from dex_mimic.evaluation.evaluate import evaluate, parser, suite_membership
from dex_mimic.evaluation.three_tests import DEX31_PREPROCESSING, active_suite, validate_references
from dex_mimic.paths import ASSETS, ROOT


class ReferenceProtocolTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.ref = self.root / 'gbtc.npz'
        model = json.loads((ASSETS / 'model.json').read_text())
        self.metadata = dict(model_sha256=model['model_sha256'], joint_names=model['joint_names'],
                             num_frames=40, goal_frames=10)
        self.suite = dict(model_sha256=model['model_sha256'], reference_preprocessing=DEX31_PREPROCESSING)
        self.write_reference()

    def write_reference(self, **arrays):
        data = dict(q=np.zeros((40, 31)), goal=np.zeros((40, 770)), metadata=json.dumps(self.metadata))
        data.update(arrays)
        np.savez_compressed(self.ref, **data)

    def write_suite(self):
        self.suite['references'] = {'gbtc': dict(reference=self.ref.name, reference_sha256=sha(self.ref))}
        path = self.root / 'suite.json'
        path.write_text(json.dumps(self.suite))
        return path

    def test_default_uses_the_31_axis_suite(self):
        expected = ROOT / 'data/evaluation/dex31_v1/suite.json'
        self.assertEqual(active_suite(), expected)
        args = parser().parse_args(['--checkpoint', 'checkpoint.pt', '--out', 'evaluation'])
        self.assertEqual(Path(args.suite), expected)

    def test_matching_reference_and_custom_suite_are_accepted(self):
        references = {'gbtc': self.ref}
        self.assertEqual(validate_references(references, suite=self.suite), DEX31_PREPROCESSING)
        self.assertIsNone(validate_references(references, suite={}))

    def test_wrong_model_or_joint_order_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'does not match the active model'):
            validate_references({'gbtc': self.ref}, suite=dict(self.suite, model_sha256='other'))
        for change in ({'model_sha256': 'other'}, {'joint_names': self.metadata['joint_names'][::-1]}):
            with self.subTest(change=change):
                self.write_reference(metadata=json.dumps(dict(self.metadata, **change)))
                with self.assertRaisesRegex(ValueError, 'Invalid 31-axis evaluation reference'):
                    validate_references({'gbtc': self.ref}, suite=self.suite)

    def test_old_width_and_inconsistent_goal_are_rejected(self):
        for data in (dict(q=np.zeros((40, 29))), dict(goal=np.zeros((40, 730)))):
            with self.subTest(shapes={k: v.shape for k, v in data.items()}):
                self.write_reference(**data)
                with self.assertRaisesRegex(ValueError, 'Invalid 31-axis evaluation reference'):
                    validate_references({'gbtc': self.ref}, suite=self.suite)

    def test_evaluator_rejects_a_missing_or_changed_reference_before_creating_output(self):
        args = SimpleNamespace(suite=str(self.write_suite()), out=str(self.root / 'out'))
        self.ref.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Reference hash mismatch'):
            evaluate(args)
        self.ref.unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'Missing local evaluation reference'):
            evaluate(args)
        self.assertFalse(Path(args.out).exists())

    def test_missing_local_suite_points_to_builder_and_custom_suite(self):
        args = SimpleNamespace(suite=str(self.root / 'missing.json'), out=str(self.root / 'out'))
        with self.assertRaisesRegex(FileNotFoundError, r'bundle eval-motion.*--suite'):
            evaluate(args)
        self.assertFalse(Path(args.out).exists())

    def test_evaluation_labels_do_not_assert_historical_training_membership(self):
        self.assertEqual(suite_membership({'evaluation_only': True, 'training_member': None}),
                         {'evaluation_only': True, 'training_member': None})
        for declaration in (False, True):
            self.assertEqual(suite_membership({'training_member': declaration}),
                             {'training_member': None, 'declared_training_member': declaration,
                              'declared_training_member_source': 'suite.references.training_member'})


if __name__ == '__main__':
    unittest.main()
