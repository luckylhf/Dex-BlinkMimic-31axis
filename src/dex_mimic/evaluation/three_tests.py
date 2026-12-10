"""Model and feature contract for Dex 31-axis evaluation references."""
import json
from pathlib import Path

import numpy as np

from dex_mimic.paths import ASSETS, ROOT

DEX31_PREPROCESSING = 'dex31_local_reference_v1'
DEX31_RELEASE = Path('data/evaluation/dex31_v1')


def active_suite():
    return ROOT / DEX31_RELEASE / 'suite.json'


def validate_references(references, *, suite):
    model = json.loads((ASSETS / 'model.json').read_text())
    model_hash = model['model_sha256']
    if (not references or not model.get('head_actuators')
            or suite.get('model_sha256', model_hash) != model_hash):
        raise ValueError('31-axis suite does not match the active model')

    joints = model['joint_names']
    for name, path in references.items():
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z['metadata']))
            frames = meta['num_frames']
            goal_width = meta['goal_frames'] * (15 + 2 * len(joints))
            if (meta.get('model_sha256') != model_hash or meta.get('joint_names') != joints
                    or z['q'].shape != (frames, len(joints)) or z['goal'].shape != (frames, goal_width)):
                raise ValueError('Invalid 31-axis evaluation reference: ' + name)
    return suite.get('reference_preprocessing')
