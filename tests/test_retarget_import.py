"""External conversion boundary: acceptance, data parity and frozen evidence."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from dex_mimic.common import sha
from dex_mimic.data.prepare import import_dataset, load_records, training_rows
from dex_mimic.data.retarget_import import import_evaluation_npz, read_result
from dex_mimic.paths import ASSETS


class RetargetImportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        evaluation = self.root / 'evaluation.json'
        evaluation.write_text(json.dumps({'cases': {'fixture': {'input_sha256': 'f' * 64}}}))
        root = patch('dex_mimic.data.heldout.ROOT', self.root)
        env = patch.dict(os.environ, DEX_EVALUATION_MANIFEST=str(evaluation), DEX_ALLOW_NO_EVALUATION_MANIFEST='0')
        for fixture in (root, env):
            fixture.start()
            self.addCleanup(fixture.stop)
        self.source = self.root / 'retarget' / 'frax'
        self.source.mkdir(parents=True)
        self.model = json.loads((ASSETS / 'model.json').read_text())
        self.write_export(self.model)

    def write_export(self, model):
        self.write('identity.json', dict(converter='dex_frax', version='0.8.1', fingerprint='fixture',
                   assets={model.get('mjcf', 'mjcf/dex_29.xml'): model['model_sha256']}, mode='frax', fps=50., input_sha256='input'))
        self.write('motion.json', dict(model_sha256=model['model_sha256'], joint_names=model['joint_names'],
                   output_fps=50., output_frames=40, quat_order='xyzw', input_sha256='input'))
        self.write('quality.json', dict(status='accepted', flags=[], frames=40))
        p = np.arange(120, dtype=np.float32).reshape(40, 3) / 1000
        q = np.tile(np.array([0., 0., 0., 1.], dtype=np.float32), (40, 1))
        j = np.tile(np.arange(len(model['joint_names']), dtype=np.float32) / 100, (40, 1))
        np.savez(self.source / 'motion.npz', root_pos=p, root_rot=q, dof_pos=j,
                 joint_names=model['joint_names'], quat_order='xyzw', fps=50.)
        np.savez(self.source / 'training.npz', body_pos_w=p[:, None], body_quat_w=q[:, None, [3, 0, 1, 2]],
                 joint_pos=j, body_names=['pelvis'], joint_names=model['joint_names'],
                 quat_order='wxyz', fps=50., model_sha256=model['model_sha256'],
                 converter='dex_frax', converter_fingerprint='fixture')
        self.run = dict(status='complete', quality='accepted', flags=[], fps=50., frames=40,
                        mode='frax', fingerprint='fixture', training_npz='training.npz')
        self.receipt()

    def write(self, name, value):
        (self.source / name).write_text(json.dumps(value))

    def receipt(self):
        self.run['files'] = {p.name: sha(p) for p in self.source.iterdir() if p.name != 'run.json'}
        self.write('run.json', self.run)

    def import_motion(self, *, exploratory=False, **metadata):
        row = dict(id='walk', source='retarget/frax', actor='subject1', sampling_group='locomotion', **metadata)
        manifest = self.root / 'sources.jsonl'
        manifest.write_text(json.dumps(row) + '\n')
        with contextlib.redirect_stdout(io.StringIO()):
            import_dataset(argparse.Namespace(manifest=manifest, out=self.root / 'imported', exploratory=exploratory))
        return load_records(self.root / 'imported' / 'records')

    def test_import_preserves_bytes_and_build_validation_needs_no_converter_source(self):
        expected = sha(self.source / 'training.npz')
        rows = self.import_motion()
        shutil.rmtree(self.root / 'retarget')
        selected = training_rows(rows)
        self.assertEqual(sha(selected[0]['output']), expected)
        self.assertEqual(selected[0]['quality'], dict(status='accepted', flags=[], frames=40))

    def test_retarget_columns_are_remapped_by_name(self):
        source_profile = self.model.get('retarget_source')
        if source_profile is None:
            self.skipTest('Active model has a single source joint order')
        self.write_export(source_profile)
        path = self.source / 'training.npz'
        expected_hash = sha(path)
        with np.load(path, allow_pickle=False) as source:
            cols = [source_profile['joint_names'].index(n) for n in self.model['joint_names']]
            expected = source['joint_pos'][:, cols]
        row, = training_rows(self.import_motion())
        self.assertEqual(row['source_training_sha256'], expected_hash)
        self.assertEqual(row['joint_column_map'], cols)
        self.assertFalse(row['arrays_unchanged'])
        with np.load(row['output'], allow_pickle=False) as output:
            self.assertEqual(output['joint_names'].tolist(), self.model['joint_names'])
            np.testing.assert_array_equal(output['joint_pos'], expected)

    def test_retarget_inertia_repair_profile_is_accepted_by_import_and_evaluation(self):
        source = self.model['retarget_source']
        repaired = dict(source, model_sha256='667acb63106772d2a8413608bd76d488abf99b414ae4247a4c29acc05c53f784')
        self.write_export(repaired)
        row, = training_rows(self.import_motion())
        self.assertEqual(row['source_model_sha256'], repaired['model_sha256'])
        output = self.root / 'eval.npz'
        body = import_evaluation_npz(self.source / 'training.npz', output)
        self.assertEqual(body['source_model_sha256'], repaired['model_sha256'])
        with np.load(output, allow_pickle=False) as z:
            self.assertEqual(z['joint_names'].tolist(), self.model['joint_names'])
            self.assertTrue(z['evaluation_only'])

    def test_review_and_unfinished_outputs_are_rejected(self):
        for status, quality, flags in [('complete', 'review', ['arm_pose']), ('running', 'accepted', [])]:
            with self.subTest(status=status, quality=quality):
                self.run.update(status=status, quality=quality, flags=flags)
                self.write('quality.json', dict(status=quality, flags=flags, frames=40))
                self.receipt()
                with self.assertRaisesRegex(ValueError, 'completed, accepted'):
                    read_result(self.source)

    def test_corrupt_export_hash_is_rejected(self):
        with (self.source / 'training.npz').open('ab') as f:
            f.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            read_result(self.source)

    def test_motion_array_mismatch_is_rejected_even_with_matching_file_hashes(self):
        path = self.source / 'motion.npz'
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        arrays['root_pos'][0, 0] += .01
        np.savez(path, **arrays)
        self.receipt()
        with self.assertRaisesRegex(ValueError, 'differs from Dex-Retarget motion'):
            read_result(self.source)

    def test_wrong_model_or_joint_order_is_rejected(self):
        meta = json.loads((self.source / 'motion.json').read_text())
        meta['joint_names'] = list(reversed(meta['joint_names']))
        self.write('motion.json', meta)
        self.receipt()
        with self.assertRaisesRegex(ValueError, 'model or joint order'):
            read_result(self.source)

    def test_evaluation_input_cannot_enter_training_release(self):
        rows = self.import_motion(evaluation_only=True)
        with np.load(rows[0]['output'], allow_pickle=False) as motion:
            self.assertTrue(bool(motion['evaluation_only']))
        with self.assertRaisesRegex(ValueError, 'evaluation motion'):
            training_rows(rows)

    def test_missing_manifest_blocks_training_before_writes_and_allows_evaluation_import(self):
        os.environ.pop('DEX_EVALUATION_MANIFEST')
        with self.assertRaisesRegex(FileNotFoundError, 'No evaluation manifest'):
            self.import_motion()
        self.assertFalse((self.root / 'imported').exists())

        row, = self.import_motion(evaluation_only=True)
        self.assertTrue(row['evaluation_only'])
        self.assertFalse(row['train_eligible'])

    def test_motion_only_evaluation_preserves_marker(self):
        self.run['training_npz'] = None
        (self.source / 'training.npz').unlink()
        self.receipt()
        row, = self.import_motion(exploratory=True, evaluation_only=True)
        with np.load(row['output'], allow_pickle=False) as motion:
            self.assertTrue(bool(motion['evaluation_only']))

    def test_heldout_source_motion_rejects_paired_training_export(self):
        manifest = self.root / 'heldout.json'
        manifest.write_text(json.dumps({'cases': {'held_out': {
            'source_motion_sha256': sha(self.source / 'motion.npz'),
        }}}))
        with patch.dict(os.environ, DEX_EVALUATION_MANIFEST=str(manifest)):
            for exploratory in (False, True):
                with self.subTest(exploratory=exploratory):
                    with self.assertRaisesRegex(ValueError, 'held-out evaluation case held_out'):
                        self.import_motion(exploratory=exploratory)
                    shutil.rmtree(self.root / 'imported')

    def test_builder_rechecks_already_imported_records_against_evaluation_suite(self):
        rows = self.import_motion()
        manifest = self.root / 'heldout.json'
        manifest.write_text(json.dumps({'cases': {'held_out': {
            'source_motion_sha256': sha(self.source / 'motion.npz'),
        }}}))
        with patch.dict(os.environ, DEX_EVALUATION_MANIFEST=str(manifest)):
            with self.assertRaisesRegex(ValueError, 'held-out evaluation case held_out'):
                training_rows(rows)

    def test_mutated_imported_evidence_or_training_is_rejected(self):
        rows = self.import_motion()
        evidence = Path(rows[0]['evidence']['quality.json']['path'])
        original = evidence.read_bytes()
        evidence.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'evidence changed'):
            training_rows(rows)
        evidence.write_bytes(original)
        with Path(rows[0]['output']).open('ab') as f:
            f.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'training data disagrees'):
            training_rows(rows)

    def test_exploratory_motion_only_preserves_flags_and_remaps(self):
        self.write_export(self.model['retarget_source'])
        flags = ['arm_pose']
        self.run.update(quality='review', flags=flags, training_npz=None)
        self.write('quality.json', dict(status='review', flags=flags, frames=40))
        (self.source / 'training.npz').unlink()
        self.receipt()
        with self.assertRaisesRegex(ValueError, 'completed, accepted'):
            read_result(self.source)

        source = self.source / 'motion.npz'
        digest = sha(source)
        with np.load(source, allow_pickle=False) as z:
            cols = [z['joint_names'].tolist().index(n) for n in self.model['joint_names']]
            expected = z['dof_pos'][:, cols]
        rows = self.import_motion(exploratory=True)
        shutil.rmtree(self.root / 'retarget')
        row, = training_rows(rows)
        self.assertEqual(row['training_policy'], 'exploratory')
        self.assertEqual(row['grade'], 'exploratory_candidate')
        self.assertEqual(row['source_npz'], 'motion.npz')
        self.assertEqual(row['source_motion_sha256'], digest)
        self.assertEqual(row['quality'], dict(status='review', flags=flags, frames=40))
        with np.load(row['output'], allow_pickle=False) as z:
            np.testing.assert_array_equal(z['joint_pos'], expected)
            np.testing.assert_array_equal(z['body_quat_w'][0, 0], [1, 0, 0, 0])
            self.assertEqual(z['source_quality_flags'].tolist(), flags)
            self.assertFalse(bool(z.get('evaluation_only', False)))

    def test_exploratory_rejects_missing_declared_training_and_unfinished_outputs(self):
        (self.source / 'training.npz').unlink()
        with self.assertRaisesRegex(ValueError, 'missing file: training.npz'):
            read_result(self.source, exploratory=True)
        self.run.update(status='running', quality='review', flags=[], training_npz=None)
        self.write('quality.json', dict(status='review', flags=[], frames=40))
        self.receipt()
        with self.assertRaisesRegex(ValueError, 'requires completed output'):
            read_result(self.source, exploratory=True)

    def test_incomplete_import_catalog_cannot_build(self):
        self.import_motion()
        catalog = self.root / 'imported' / 'catalog.json'
        value = json.loads(catalog.read_text())
        value['status'] = 'importing'
        catalog.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, 'completed Dex-Retarget import'):
            load_records(catalog.parent / 'records')


if __name__ == '__main__':
    unittest.main()
