"""Checkpoint identities for reference data with per-clip or per-frame state."""
import os
from pathlib import Path

from dex_mimic.common import sha


def reference_mode(args):
    if args.data_release:
        return 'live' if os.environ.get('DEX_LIVE_REFERENCE_INDEX') else 'shards'
    return 'compact' if args.compact_reference else 'directory'


def directory_identity(files, weights):
    return dict(mode='directory',
                ordered_motions=[[Path(file).name, sha(file)] for file in files],
                sampling_weights_sha256=sha(weights) if weights.is_file() else None)


def validate_resume_reference(checkpoint, current):
    parent = checkpoint['args'].get('reference_identity')
    if parent is None:
        state = checkpoint.get('reference_rotation')
        if state:
            parent = dict(mode='live' if 'live_records' in state else 'shards',
                          manifest_sha256=state['dataset_sha256'])
        else:
            raise ValueError('Checkpoint has no verified training reference identity; '
                             'start a new run for this dataset')
    if parent != current:
        raise ValueError('Resume requires the same training reference mode and content')
