"""Compare motion identities against the configured local evaluation suites."""
import json
import os
from pathlib import Path
import re
import warnings

from dex_mimic.paths import ROOT

SOURCE_FILES = {'source_motion_sha256': 'motion.npz', 'source_training_sha256': 'training.npz'}
HASH_FIELDS = (*SOURCE_FILES, 'motion_sha256', 'reference_sha256', 'output_sha256', 'training_sha256', 'input_sha256')


def source_hashes(run):
    return {key: run['files'][name] for key, name in SOURCE_FILES.items() if name in run['files']}


def evaluation_hashes():
    paths = []
    default = ROOT / 'data/evaluation/dex31_v1/manifest.json'
    if default.exists() or default.is_symlink():
        paths.append(default)
    configured = os.environ.get('DEX_EVALUATION_MANIFEST')
    if configured is not None:
        if not configured.strip():
            raise ValueError('DEX_EVALUATION_MANIFEST must point to a local evaluation manifest.json')
        path = Path(configured).expanduser().resolve()
        if path not in paths:
            paths.append(path)
    if not paths:
        if os.environ.get('DEX_ALLOW_NO_EVALUATION_MANIFEST') == '1':
            warnings.warn('DEX_ALLOW_NO_EVALUATION_MANIFEST=1: no evaluation manifest found. '
                          'Training input hashes will not be checked against evaluation cases.', RuntimeWarning)
            return {}
        raise FileNotFoundError(
            f'No evaluation manifest at {default}. '
            'Generate one with dex-mimic bundle eval-motion or set DEX_EVALUATION_MANIFEST to an existing manifest.json. '
            'For training without an evaluation suite, set DEX_ALLOW_NO_EVALUATION_MANIFEST=1.'
        )
    hashes = {}
    for path in paths:
        try:
            manifest = json.loads(path.read_text())
        except FileNotFoundError as exc:
            raise FileNotFoundError(f'Evaluation manifest does not exist: {path}') from exc
        except (ValueError, IsADirectoryError) as exc:
            raise ValueError(f'{path}: expected the manifest.json produced by bundle eval-motion') from exc
        cases = manifest.get('cases') if isinstance(manifest, dict) else None
        if not isinstance(cases, dict) or not cases:
            raise ValueError(f'{path}: expected a nonempty cases object from bundle eval-motion')
        for name, case in cases.items():
            if not isinstance(case, dict) or not any(key in case for key in HASH_FIELDS):
                raise ValueError(f'{path}: missing evaluation fingerprints for {name}')
            for key in HASH_FIELDS:
                if key in case:
                    digest = case[key]
                    if not isinstance(digest, str) or re.fullmatch(r'[a-fA-F0-9]{64}', digest) is None:
                        raise ValueError(f'{path}: invalid SHA-256 for {name} ({key})')
                    hashes[digest.lower()] = name
    return hashes


def reject_evaluation(identity, heldout, label):
    for key in HASH_FIELDS:
        digest = identity.get(key)
        if isinstance(digest, str) and (case := heldout.get(digest.lower())) is not None:
            raise ValueError(f'{label}: matches held-out evaluation case {case} ({key})')
