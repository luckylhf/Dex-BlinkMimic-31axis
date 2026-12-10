"""Protect training inputs from local evaluation cases, including in a fresh checkout."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

from dex_mimic.data.heldout import evaluation_hashes, reject_evaluation


class HeldoutManifestTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.default = self.root / 'data/evaluation/dex31_v1/manifest.json'
        self.configured = self.root / 'separate' / 'manifest.json'
        root = patch('dex_mimic.data.heldout.ROOT', self.root)
        root.start()
        self.addCleanup(root.stop)
        environment = patch.dict(os.environ, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def write_manifest(self, path, case, digest):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'cases': {case: {'input_sha256': digest}}}))

    def test_missing_local_manifest_requires_exact_opt_in(self):
        for value in ('0', 'yes'):
            with patch.dict(os.environ, DEX_ALLOW_NO_EVALUATION_MANIFEST=value):
                with self.assertRaisesRegex(FileNotFoundError, r'DEX_ALLOW_NO_EVALUATION_MANIFEST=1'):
                    evaluation_hashes()
        with self.assertRaisesRegex(FileNotFoundError, r'bundle eval-motion'):
            evaluation_hashes()
        with patch.dict(os.environ, DEX_ALLOW_NO_EVALUATION_MANIFEST='1'), warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter('default', RuntimeWarning)
            self.assertEqual(evaluation_hashes(), {})
            self.assertEqual(evaluation_hashes(), {})
        self.assertEqual(len(seen), 1)
        self.assertIn('no evaluation manifest found', str(seen[0].message))

    def test_opt_in_preserves_default_and_explicit_hashes(self):
        self.write_manifest(self.default, 'default_case', 'a' * 64)
        self.write_manifest(self.configured, 'separate_case', 'B' * 64)
        with patch.dict(os.environ, DEX_EVALUATION_MANIFEST=str(self.configured),
                        DEX_ALLOW_NO_EVALUATION_MANIFEST='1'):
            hashes = evaluation_hashes()
        self.assertEqual(hashes, {'a' * 64: 'default_case', 'b' * 64: 'separate_case'})
        with self.assertRaisesRegex(ValueError, 'held-out evaluation case separate_case'):
            reject_evaluation({'input_sha256': 'B' * 64}, hashes, 'motion')

    def test_explicit_missing_or_empty_path_cannot_opt_out(self):
        with patch.dict(os.environ, DEX_EVALUATION_MANIFEST=str(self.configured),
                        DEX_ALLOW_NO_EVALUATION_MANIFEST='1'):
            with self.assertRaisesRegex(FileNotFoundError, 'Evaluation manifest does not exist'):
                evaluation_hashes()
        with patch.dict(os.environ, DEX_EVALUATION_MANIFEST='', DEX_ALLOW_NO_EVALUATION_MANIFEST='1'):
            with self.assertRaisesRegex(ValueError, 'DEX_EVALUATION_MANIFEST must point to'):
                evaluation_hashes()

    def test_opt_in_does_not_hide_broken_default_symlink(self):
        self.default.parent.mkdir(parents=True)
        self.default.symlink_to(self.configured)
        with patch.dict(os.environ, DEX_ALLOW_NO_EVALUATION_MANIFEST='1'):
            with self.assertRaisesRegex(FileNotFoundError, 'Evaluation manifest does not exist'):
                evaluation_hashes()

    def test_opt_in_does_not_hide_malformed_manifests(self):
        for path in (self.default, self.configured):
            path.parent.mkdir(parents=True, exist_ok=True)
            environment = {'DEX_ALLOW_NO_EVALUATION_MANIFEST': '1'}
            if path == self.configured:
                environment['DEX_EVALUATION_MANIFEST'] = str(path)
            with patch.dict(os.environ, environment):
                for content in ('{', '[]', '{"cases": {}}', '{"cases": {"no_hashes": {}}}',
                                json.dumps({'cases': {'bad_hash': {'input_sha256': 'z' * 64}}})):
                    with self.subTest(path=path, content=content):
                        path.write_text(content)
                        with self.assertRaisesRegex(ValueError, 'bundle eval-motion|fingerprints|SHA-256'):
                            evaluation_hashes()
            path.unlink()


if __name__ == '__main__':
    unittest.main()
