"""Resume on movable data with stable clip order and sampling weights."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from dex_mimic.training.reference_identity import directory_identity, validate_resume_reference


class ReferenceIdentityTests(unittest.TestCase):
    def test_compact_resume_rejects_changed_order_or_mode(self):
        parent = dict(mode='compact', manifest_sha256='a', pack_sha256='pack')
        checkpoint = {'args': {'reference_identity': parent}}
        validate_resume_reference(checkpoint, parent.copy())
        for current in (dict(parent, manifest_sha256='different_order'),
                        dict(parent, pack_sha256='other_pack'),
                        dict(parent, mode='directory')):
            with self.subTest(current=current):
                with self.assertRaisesRegex(ValueError, 'same training reference'):
                    validate_resume_reference(checkpoint, current)

    def test_unverifiable_legacy_compact_resume_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'no verified training reference'):
            validate_resume_reference({'args': {'compact_reference': 'cache/compact.pt'}},
                                      {'mode': 'compact'})

    def test_legacy_bounded_resume_uses_saved_dataset_hash_and_mode(self):
        state = {'dataset_sha256': 'seed', 'live_records': []}
        checkpoint = {'args': {}, 'reference_rotation': state}
        validate_resume_reference(checkpoint, dict(mode='live', manifest_sha256='seed'))
        with self.assertRaisesRegex(ValueError, 'same training reference'):
            validate_resume_reference(checkpoint, dict(mode='shards', manifest_sha256='seed'))

    def test_directory_identity_tracks_order_bytes_and_sampling_weights(self):
        with TemporaryDirectory() as temp:
            a, b, weights = (Path(temp) / name for name in ('a.npz', 'b.npz', 'sampling_weights.json'))
            a.write_bytes(b'a')
            b.write_bytes(b'b')
            original = directory_identity([a, b], weights)
            self.assertNotEqual(original, directory_identity([b, a], weights))
            weights.write_text('{"a": 1, "b": 2}')
            self.assertNotEqual(original, directory_identity([a, b], weights))
            weights.unlink()
            a.write_bytes(b'changed')
            self.assertNotEqual(original, directory_identity([a, b], weights))
