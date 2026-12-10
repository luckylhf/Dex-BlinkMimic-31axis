"""Lift a verified frozen Dex 29-axis training clip into the 31-axis model."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from dex_mimic.common import sha
from dex_mimic.paths import ASSETS, model_mjcf
from .heldout import reject_evaluation
from .retarget_import import CONVERTER, EXPLORATORY_GRADE, EXPLORATORY_POLICY, read_json, validate_training

LEGACY29 = 'legacy29'
NATIVE31 = 'native31'
HEAD_JOINTS = ('head_yaw_joint', 'head_pitch_joint')
EVIDENCE = ('run.json', 'quality.json', 'motion.check.json')
HEAD_REFERENCE = 'zero_filled'


def profiles():
    target = read_json(ASSETS / 'model.json')
    joints = target['joint_names']
    if (len(joints) != 31 or set(target.get('head_actuators', {})) != set(HEAD_JOINTS)
            or not set(HEAD_JOINTS) <= set(joints) or sha(model_mjcf(target)) != target['model_sha256']):
        raise ValueError('Legacy data requires the active Dex 31-axis model')
    for name in HEAD_JOINTS:
        limits = target['joint_limits'][name]
        if not float(limits['lower']) <= 0 <= float(limits['upper']):
            raise ValueError(f'Head zero is outside the target limits: {name}')
    # Dex's preserved 29-axis MJCF lists the actuated joint names in source order.
    old_xml = ASSETS / 'mjcf/dex_29.xml'
    legacy_joints = [node.attrib['joint'] for node in ElementTree.parse(old_xml).findall('actuator/*')]
    if len(legacy_joints) != 29 or set(legacy_joints) != set(joints) - set(HEAD_JOINTS):
        raise ValueError('Legacy model does not match the body joints of the active model')
    return (dict(model_sha256=sha(old_xml), joint_names=legacy_joints), target)


def archive_row(manifest, filename):
    if (manifest.get('fps') != 50. or manifest.get('reader_parity_verified') is not True
            or manifest.get('original_acceptance_unchanged') is not True):
        raise ValueError('Expected a verified Dex 29-axis frozen manifest')
    matches = [row for row in manifest['motions'] if row['training_file'] == filename]
    if len(matches) != 1 or matches[0]['name'] + '.npz' != filename:
        raise ValueError(f'Expected one frozen entry for {filename}')
    return matches[0]


def checked_receipts(archive, receipt):
    run, quality, check = (receipt[name] for name in EVIDENCE)
    flags = quality.get('flags')
    frames = archive['frames']
    if (run.get('status') != 'complete' or not isinstance(frames, int) or frames < 33
            or archive.get('fps') != 50. or run.get('fps') != 50. or check.get('fps') != 50.
            or any(item.get('frames') != frames for item in (run, quality, check))
            or quality.get('status') not in ('accepted', 'accepted_with_notes', 'review')
            or quality['status'] != archive['original_quality_status'] or run.get('quality') != quality['status']
            or not isinstance(flags, list) or not all(isinstance(flag, str) for flag in flags)
            or flags != archive['original_quality_flags'] or run.get('flags') != flags
            or run.get('files', {}).get('motion.npz') != archive['source_motion_sha256']
            or not run.get('fingerprint')):
        raise ValueError('Legacy receipts disagree with the frozen motion')
    sources = dict(source_training_sha256=archive['training_sha256'],
                   source_motion_sha256=archive['source_motion_sha256'],
                   input_sha256=archive['source_sha256'])
    if any(not isinstance(h, str) or len(h) != 64 or any(c not in '0123456789abcdef' for c in h)
           for h in sources.values()):
        raise ValueError('Legacy motion has invalid source hashes')
    return run, quality, sources


def import_legacy(source, target, evidence_dir, heldout, *, evaluation_only):
    source = Path(source)
    profile, model = profiles()
    archive_path = source.parent / 'manifest.json'
    archive_item = dict(path=str(archive_path), sha256=sha(archive_path))
    archive = archive_row(read_json(archive_path), source.name)
    old_evidence = source.parent / 'evidence' / archive['name']
    files = {name: old_evidence / name for name in EVIDENCE}
    hashes = {name: sha(path) for name, path in files.items()}
    run, quality, inputs = checked_receipts(archive, {name: read_json(path) for name, path in files.items()})
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != inputs['source_training_sha256']:
        raise ValueError(f'Legacy training file hash differs from the frozen manifest: {source}')
    if not evaluation_only:
        reject_evaluation(inputs, heldout, source.name)
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            if 'evaluation_only' in z and bool(z['evaluation_only']):
                raise ValueError(f'{source}: evaluation motion is not eligible for training')

    p, q, body_joints = validate_training(BytesIO(raw), profile, archive['frames'], run['fingerprint'])
    target_names = model['joint_names']
    body_columns = [target_names.index(name) for name in profile['joint_names']]
    joints = np.zeros((archive['frames'], len(target_names)), dtype=body_joints.dtype)
    joints[:, body_columns] = body_joints
    provenance = dict(source_model_sha256=profile['model_sha256'], **inputs,
                      source_kind=LEGACY29, head_reference=HEAD_REFERENCE)
    np.savez_compressed(
        target, body_names=['pelvis'], body_pos_w=p[:, None], body_quat_w=q[:, None],
        joint_pos=joints, joint_names=target_names, model_sha256=model['model_sha256'],
        fps=50., quat_order='wxyz', source_quality_status=quality['status'],
        source_quality_flags=np.asarray(quality['flags'], dtype=str), evaluation_only=evaluation_only,
        converter=CONVERTER, converter_fingerprint=run['fingerprint'],
        training_policy=EXPLORATORY_POLICY, **provenance,
    )

    evidence_dir.mkdir()
    receipts = {}
    for name, path in files.items():
        copy = evidence_dir / name
        copy.write_bytes(path.read_bytes())
        if sha(copy) != hashes[name]:
            raise ValueError(f'Legacy evidence changed during import: {name}')
        receipts[name] = dict(path=str(copy), sha256=hashes[name])
    manifest_copy = evidence_dir.parent / f'legacy29-{archive_item["sha256"]}.json'
    if not manifest_copy.exists():
        manifest_copy.write_bytes(archive_path.read_bytes())
    if sha(manifest_copy) != archive_item['sha256']:
        raise ValueError('Legacy frozen manifest changed during import')
    receipts['manifest.json'] = dict(path=str(manifest_copy), sha256=archive_item['sha256'])
    return dict(source_npz=source.name, grade=EXPLORATORY_GRADE, frames=archive['frames'],
                converter_fingerprint=run['fingerprint'], solver_mode=run['mode'], quality=quality,
                evidence=receipts, arrays_unchanged=False, **provenance)


def validate_legacy_record(record):
    evidence = record['evidence']
    if set(evidence) != {*EVIDENCE, 'manifest.json'}:
        raise ValueError('Incomplete imported 29-axis evidence')
    copied = {}
    for name, item in evidence.items():
        if sha(item['path']) != item['sha256']:
            raise ValueError(f'Legacy evidence changed: {name}')
        copied[name] = read_json(item['path'])
    archive = archive_row(copied['manifest.json'], Path(record['source']).name)
    run, quality, inputs = checked_receipts(archive, copied)
    profile, model = profiles()
    block = dict(source_model_sha256=profile['model_sha256'], **inputs,
                 source_kind=LEGACY29, head_reference=HEAD_REFERENCE)
    expected = dict(source_npz=archive['training_file'], grade=EXPLORATORY_GRADE,
                    frames=archive['frames'], quality=quality, converter_fingerprint=run['fingerprint'],
                    solver_mode=run['mode'], training_policy=EXPLORATORY_POLICY,
                    arrays_unchanged=False, **block)
    if any(record.get(key) != val for key, val in expected.items()):
        raise ValueError('Legacy import record differs from its evidence')
    if sha(record['output']) != record['output_sha256']:
        raise ValueError('Imported 31-axis file from legacy data changed')
    evaluation_only = record.get('evaluation_only', False)
    if (record.get('train_eligible') is not (evaluation_only is False)
            or record.get('split') != ('evaluation' if evaluation_only else 'train')):
        raise ValueError('Legacy import record has inconsistent training eligibility')
    with np.load(record['output'], allow_pickle=False) as z:
        if (any(str(z[key]) != val for key, val in block.items())
                or str(z['training_policy']) != EXPLORATORY_POLICY
                or str(z['source_quality_status']) != quality['status']
                or z['source_quality_flags'].tolist() != quality['flags']
                or bool(z['evaluation_only']) != evaluation_only):
            raise ValueError('Legacy import NPZ differs from its provenance')
    _, _, joints = validate_training(record['output'], model, archive['frames'], run['fingerprint'])
    if np.any(joints[:, [model['joint_names'].index(name) for name in HEAD_JOINTS]]):
        raise ValueError('Legacy import head reference must stay at zero')
    return inputs
