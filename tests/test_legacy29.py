"""The explicit legacy path preserves old motion provenance and neutral head targets."""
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
from dex_mimic.data.legacy29 import HEAD_JOINTS, profiles
from dex_mimic.data.prepare import import_dataset, load_records, training_rows
from dex_mimic.data.retarget_import import CONVERTER, EXPLORATORY_GRADE


class Legacy29Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        manifest = self.root / 'evaluation.json'
        manifest.write_text(json.dumps({'cases': {'fixture': {'input_sha256': 'f' * 64}}}))
        root = patch('dex_mimic.data.heldout.ROOT', self.root)
        env = patch.dict(os.environ, DEX_EVALUATION_MANIFEST=str(manifest))
        for fixture in (root, env):
            fixture.start()
            self.addCleanup(fixture.stop)
        self.archive = self.root / 'archive'
        evidence = self.archive / 'evidence' / 'walk'
        evidence.mkdir(parents=True)
        self.source = self.archive / 'walk.npz'
        self.old, self.model = profiles()
        self.frames = 40
        self.p = np.arange(self.frames * 3, dtype=np.float32).reshape(-1, 3) / 100
        self.q = np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (self.frames, 1))
        self.joints = np.arange(self.frames * 29, dtype=np.float32).reshape(-1, 29) / 10000
        self.flags = ['support_review']
        self.write_source(self.old['model_sha256'])
        self.row = dict(name='walk', fps=50., frames=self.frames, training_file=self.source.name,
                        training_sha256=sha(self.source), source_sha256='a' * 64,
                        source_motion_sha256='b' * 64, original_quality_status='review',
                        original_quality_flags=self.flags)
        self.write_manifest()
        self.run = dict(status='complete', quality='review', flags=self.flags, fps=50., frames=self.frames,
                        mode='hybrid', fingerprint='fixture', files={'motion.npz': 'b' * 64})
        for name, data in {
            'run.json':self.run, 'quality.json':dict(status='review', frames=self.frames, flags=self.flags),
            'motion.check.json':dict(frames=self.frames, fps=50.),
        }.items():
            (evidence / name).write_text(json.dumps(data))

    def write_source(self, model_hash):
        np.savez(self.source, body_pos_w=self.p[:, None], body_quat_w=self.q[:, None],
                 joint_pos=self.joints, body_names=['pelvis'], joint_names=self.old['joint_names'],
                 quat_order='wxyz', fps=50., model_sha256=model_hash, converter=CONVERTER,
                 converter_fingerprint='fixture')

    def write_manifest(self):
        (self.archive / 'manifest.json').write_text(json.dumps(dict(
            reader_parity_verified=True, original_acceptance_unchanged=True, fps=50., motions=[self.row])))

    def import_rows(self, *, opt_in=True, exploratory=True, evaluation_only=False, duplicate=False):
        row = dict(id='selected', source=str(self.source), source_kind='legacy29',
                   sampling_group='locomotion', actor='subject1', evaluation_only=evaluation_only)
        rows = [row, dict(row, id='duplicate')] if duplicate else [row]
        m = self.root / 'sources.jsonl'
        m.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        out = self.root / 'imported'
        with contextlib.redirect_stdout(io.StringIO()):
            import_dataset(argparse.Namespace(manifest=m, out=out, exploratory=exploratory, allow_legacy29=opt_in))
        return load_records(out / 'records')

    def test_legacy_requires_exploratory_opt_in(self):
        for exploratory, opt_in in ((True, False), (False, False), (False, True)):
            with self.subTest(exploratory=exploratory, opt_in=opt_in):
                with self.assertRaisesRegex(ValueError, 'requires import-exploratory'):
                    self.import_rows(opt_in=opt_in, exploratory=exploratory)

    def test_legacy_lifts_only_head_and_preserves_evidence(self):
        records = self.import_rows()
        shutil.rmtree(self.archive)
        row, = training_rows(records)
        self.assertEqual(row['grade'], EXPLORATORY_GRADE)
        self.assertEqual(row['quality']['flags'], self.flags)
        self.assertEqual(row['input_sha256'], self.row['source_sha256'])
        self.assertEqual(row['source_model_sha256'], self.old['model_sha256'])
        self.assertEqual(row['head_reference'], 'zero_filled')
        names = self.model['joint_names']
        with np.load(row['output'], allow_pickle=False) as z:
            np.testing.assert_array_equal(z['joint_pos'][:, [names.index(n) for n in self.old['joint_names']]], self.joints)
            np.testing.assert_array_equal(z['joint_pos'][:, [names.index(n) for n in HEAD_JOINTS]], 0.)
            np.testing.assert_array_equal(z['body_pos_w'][:, 0], self.p)
            np.testing.assert_array_equal(z['body_quat_w'][:, 0], self.q)
            self.assertEqual(str(z['model_sha256']), self.model['model_sha256'])
        catalog = json.loads((self.root / 'imported' / 'catalog.json').read_text())
        self.assertEqual(catalog['source_mix'], {'legacy29': dict(clips=1, frames=self.frames)})

    def test_legacy_rejects_changed_blob_or_wrong_model(self):
        self.write_source('not-the-archived-model')
        with self.assertRaisesRegex(ValueError, 'hash differs'):
            self.import_rows()
        shutil.rmtree(self.root / 'imported')
        self.row['training_sha256'] = sha(self.source)
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, 'NPZ converter/model/joints'):
            self.import_rows()

    def test_legacy_evaluation_markers_survive_materialization(self):
        rows = self.import_rows(evaluation_only=True)
        with np.load(rows[0]['output'], allow_pickle=False) as z:
            self.assertTrue(bool(z['evaluation_only']))
        with self.assertRaisesRegex(ValueError, 'evaluation motion'):
            training_rows(rows)

    def test_legacy_rejects_input_shared_with_held_out_case(self):
        with patch('dex_mimic.data.prepare.evaluation_hashes', return_value={'a' * 64: 'heldout'}):
            with self.assertRaisesRegex(ValueError, 'held-out evaluation case heldout'):
                self.import_rows()

    def test_legacy_rejects_duplicate_input_under_a_new_id(self):
        with self.assertRaisesRegex(ValueError, 'share an original source'):
            self.import_rows(duplicate=True)

    def test_legacy_revalidates_zero_head_before_building(self):
        row, = self.import_rows()
        path = Path(row['output'])
        with np.load(path, allow_pickle=False) as z:
            arrays = {name: z[name] for name in z.files}
        arrays['joint_pos'][0, self.model['joint_names'].index(HEAD_JOINTS[0])] = .25
        np.savez(path, **arrays)
        row['output_sha256'] = sha(path)
        with self.assertRaisesRegex(ValueError, 'head reference must stay at zero'):
            training_rows([row])


if __name__ == '__main__':
    unittest.main()
