"""Verify Dex-Retarget exports and normalize their motion arrays."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from dex_mimic.common import sha
from dex_mimic.paths import ASSETS, model_mjcf

RETARGET_URL = 'https://github.com/luckylhf/Dex-Retarget'
CONVERTER = 'dex_frax'
EVIDENCE_FILES = ('run.json', 'identity.json', 'motion.json', 'quality.json')
QUALIFIED_POLICY = 'all_qualified'
EXPLORATORY_POLICY = 'exploratory'
QUALIFIED_GRADE = 'A_kinematic_candidate'
EXPLORATORY_GRADE = 'exploratory_candidate'


def read_json(path):
    return json.loads(Path(path).read_text())


def motion_source_profiles(model):
    yield model
    source = model.get('retarget_source')
    if source is not None:
        yield source
        for digest in source.get('compatible_model_sha256', ()):
            yield dict(source, model_sha256=digest)


def validate_evidence(evidence, *, exploratory=False):
    run, identity, meta, quality = (evidence[n] for n in EVIDENCE_FILES)
    model = read_json(ASSETS / 'model.json')
    if sha(model_mjcf(model, ASSETS)) != model["model_sha256"]:
        raise ValueError('Training model XML differs from its model manifest')
    if exploratory:
        if len(model['joint_names']) != 31 or not model.get('head_actuators'):
            raise ValueError('Exploratory import requires the active 31-axis model')
        flags = quality.get('flags')
        if (run.get('status') != 'complete' or run.get('preview_output')
                or quality.get('status') not in ('accepted', 'accepted_with_notes', 'review')
                or run.get('quality') != quality.get('status') or not isinstance(flags, list)
                or not all(isinstance(flag, str) for flag in flags) or run.get('flags') != flags):
            raise ValueError('Exploratory import requires completed output and matching original quality evidence')
    elif (run.get('status') != 'complete' or run.get('quality') != 'accepted'
          or quality.get('status') != 'accepted' or run.get('flags') != []
          or quality.get('flags') != []):
        raise ValueError('Only completed, accepted Dex-Retarget results with no flags may be imported')
    if identity.get('converter') != CONVERTER:
        raise ValueError('Convert human motion with ' + RETARGET_URL)
    fingerprint = identity.get('fingerprint')
    if not fingerprint or fingerprint != run.get('fingerprint'):
        raise ValueError('Dex-Retarget conversion fingerprint mismatch')
    source_model = next((p for p in motion_source_profiles(model)
                         if meta.get('model_sha256') == p['model_sha256']
                         and meta.get('joint_names') == p['joint_names']
                         and identity.get('assets', {}).get(str(model_mjcf(p, Path()))) == p['model_sha256']), None)
    if source_model is None:
        raise ValueError('Dex-Retarget model or joint order differs from the approved source profiles')
    if (run.get('fps') != 50. or meta.get('output_fps') != 50.
            or identity.get('fps') != 50. or meta.get('quat_order') != 'xyzw'):
        raise ValueError('Expected Dex-Retarget 50 Hz output with explicit XYZW motion convention')
    if (run.get('frames') != quality.get('frames')
            or run.get('frames') != meta.get('output_frames')
            or not isinstance(run.get('frames'), int) or run['frames'] < 33):
        raise ValueError('Inconsistent frame counts or fewer than 33 training frames')
    if (identity.get('mode') != run.get('mode')
            or identity.get('input_sha256') != meta.get('input_sha256')):
        raise ValueError('Dex-Retarget input or solver mode identity mismatch')
    return source_model


def validate_training(path, model, frames, fingerprint):
    with np.load(path, allow_pickle=False) as z:
        if (str(z['converter']) != CONVERTER or str(z['converter_fingerprint']) != fingerprint
                or str(z['model_sha256']) != model['model_sha256']
                or z['joint_names'].tolist() != model['joint_names']
                or float(z['fps']) != 50. or str(z['quat_order']) != 'wxyz'):
            raise ValueError('Training NPZ converter/model/joints/frame convention mismatch')
        root = z['body_names'].tolist().index('pelvis')
        p, q, j = z['body_pos_w'][:, root], z['body_quat_w'][:, root], z['joint_pos']
        validate_motion_arrays(p, q, j, frames, len(model['joint_names']))
        return p.copy(), q.copy(), j.copy()


def validate_motion_arrays(p, q, j, frames, joints):
    if (p.shape != (frames, 3) or q.shape != (frames, 4) or j.shape != (frames, joints)
            or not all(np.isfinite(x).all() for x in (p, q, j))
            or not np.allclose(np.linalg.norm(q, axis=1), 1., atol=1e-3, rtol=0)):
        raise ValueError('Invalid motion NPZ shapes, values or quaternion norms')


def training_source(run, *, exploratory=False):
    declared = run.get('training_npz')
    hashed = 'training.npz' in run.get('files', {})
    if declared == 'training.npz' and hashed:
        return 'training.npz'
    if exploratory and not declared and not hashed:
        return 'motion.npz'
    raise ValueError('Missing or inconsistent training export in Dex-Retarget receipt')


def training_grade(evidence, *, exploratory=False):
    quality = evidence['quality.json']
    if (quality['status'] == 'accepted' and not quality['flags']
            and training_source(evidence['run.json'], exploratory=exploratory) == 'training.npz'):
        return QUALIFIED_GRADE
    return EXPLORATORY_GRADE


def read_motion_arrays(z, model, frames):
    if (str(z['quat_order']) != 'xyzw' or float(z['fps']) != 50.
            or z['joint_names'].tolist() != model['joint_names']
            or ('model_sha256' in z and str(z['model_sha256']) != model['model_sha256'])):
        raise ValueError('Motion NPZ model, joint order or frame convention mismatch')
    p, q, j = z['root_pos'], z['root_rot'], z['dof_pos']
    validate_motion_arrays(p, q, j, frames, len(model['joint_names']))
    return p, q[:, [3, 0, 1, 2]], j


def read_result(folder, *, exploratory=False):
    folder = Path(folder).resolve()
    evidence = {n: read_json(folder / n) for n in EVIDENCE_FILES}
    model = validate_evidence(evidence, exploratory=exploratory)
    run = evidence['run.json']
    source = training_source(run, exploratory=exploratory)
    names = EVIDENCE_FILES[1:] + ('motion.npz',)
    if source == 'training.npz':
        names += (source,)
    for name in names:
        path = folder / name
        if not path.is_file() or sha(path) != run['files'].get(name):
            raise ValueError('Dex-Retarget output hash mismatch or missing file: ' + name)
    with np.load(folder / 'motion.npz', allow_pickle=False) as z:
        motion = read_motion_arrays(z, model, run['frames'])
    if source == 'training.npz':
        training = validate_training(folder / source, model, run['frames'], run['fingerprint'])
        if not all(np.array_equal(a, b) for a, b in zip(training, motion)):
            raise ValueError('Training NPZ differs from Dex-Retarget motion arrays')
    # Catch a producer changing files during the read, including its completion receipt.
    hashes = {n: sha(folder / n) for n in EVIDENCE_FILES}
    if any(read_json(folder / n) != evidence[n] for n in EVIDENCE_FILES):
        raise ValueError('Dex-Retarget evidence changed while importing')
    for name in names:
        if sha(folder / name) != run['files'][name]:
            raise ValueError('Dex-Retarget output changed while importing: ' + name)
    return evidence, hashes


def materialize_training(source, target, evidence, *, exploratory=False, evaluation_only=False):
    """Write a training input from the verified producer file."""
    model = read_json(ASSETS / 'model.json')
    source_profile = validate_evidence(evidence, exploratory=exploratory)
    run = evidence['run.json']
    filename = training_source(run, exploratory=exploratory)
    source = Path(source)
    if source.name != filename:
        raise ValueError('Training source differs from the producer receipt')
    raw = source.read_bytes()
    source_hash = hashlib.sha256(raw).hexdigest()
    if source_hash != run['files'][filename]:
        raise ValueError('Source NPZ changed during import')
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        if not evaluation_only and 'evaluation_only' in z and bool(z['evaluation_only']):
            raise ValueError(f'{source}: evaluation motion is not eligible for training')
        if filename == 'training.npz':
            return write_normalized_training(raw, target, source_profile, model,
                                             evaluation_only=evaluation_only)
        quality = evidence['quality.json']
        metadata = dict(evaluation_only=True) if evaluation_only else {}
        return write_normalized_motion(z, target, source_profile, model, run['frames'], source_hash,
               converter=CONVERTER, converter_fingerprint=run['fingerprint'],
               training_policy=EXPLORATORY_POLICY, source_quality_status=quality['status'],
               source_quality_flags=np.asarray(quality['flags'], dtype=str), **metadata)


def joint_column_map(source_profile, model):
    source_names = source_profile['joint_names']
    target_names = model['joint_names']
    if len(source_names) != len(target_names) or set(source_names) != set(target_names):
        raise ValueError('Source joint names do not form the training joint set')
    return [source_names.index(name) for name in target_names]


def write_normalized_motion(z, target, source_profile, model, frames, source_hash, **metadata):
    p, q, j = read_motion_arrays(z, source_profile, frames)
    columns = joint_column_map(source_profile, model)
    timing = {key: z[key] for key in ('source_time_s', 'source_frame_float', 'source_fps') if key in z}
    np.savez_compressed(target, body_names=['pelvis'], body_pos_w=p[:, None], body_quat_w=q[:, None],
                        joint_pos=j[:, columns], joint_names=model['joint_names'], fps=50.,
                        quat_order='wxyz', model_sha256=model['model_sha256'], **metadata,
                        source_model_sha256=source_profile['model_sha256'], source_motion_sha256=source_hash, **timing)
    return dict(arrays_unchanged=False, source_motion_sha256=source_hash,
                source_model_sha256=source_profile['model_sha256'], joint_column_map=columns)


def write_normalized_training(raw, target, source_profile, model, *, evaluation_only=False):
    source_hash = hashlib.sha256(raw).hexdigest()
    if source_profile['model_sha256'] == model['model_sha256'] and not evaluation_only:
        Path(target).write_bytes(raw)
        return {}
    target_names = model['joint_names']
    columns = joint_column_map(source_profile, model)
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        fields = ('body_names', 'body_pos_w', 'body_quat_w', 'fps', 'quat_order',
                  'converter', 'converter_fingerprint', 'storage_format',
                  'source_time_s', 'source_frame_float', 'source_fps')
        arrays = {k: z[k] for k in fields if k in z}
        arrays['joint_pos'] = z['joint_pos'][:, columns]
    arrays.update(joint_names=target_names, model_sha256=model['model_sha256'],
                  source_model_sha256=source_profile['model_sha256'], source_training_sha256=source_hash)
    if evaluation_only:
        arrays['evaluation_only'] = True
    np.savez_compressed(target, **arrays)
    return dict(arrays_unchanged=False, source_training_sha256=source_hash,
                source_model_sha256=source_profile['model_sha256'], joint_column_map=columns)


def import_evaluation_npz(source, target):
    """Normalize an explicitly supplied 31-axis evaluation input without granting training eligibility."""
    model = read_json(ASSETS / 'model.json')
    if not model.get('head_actuators') or sha(model_mjcf(model, ASSETS)) != model['model_sha256']:
        raise ValueError('Evaluation requires the verified 31-axis training model')
    raw = Path(source).read_bytes()
    source_hash = hashlib.sha256(raw).hexdigest()
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        names, digest = z['joint_names'].tolist(), str(z['model_sha256'])
        profile = next((p for p in motion_source_profiles(model)
                        if p['joint_names'] == names and p['model_sha256'] == digest), None)
        if profile is None:
            raise ValueError('Evaluation NPZ model or joint order is not approved')
        if 'dof_pos' in z:
            frames = len(z['dof_pos'])
            if frames < 33:
                raise ValueError('Evaluation motion has fewer than 33 frames')
            result = write_normalized_motion(z, target, profile, model, frames, source_hash, evaluation_only=True)
            return dict(frames=frames, source_model_sha256=digest, source_motion_sha256=source_hash,
                        source_format='motion_npz', joint_column_map=result['joint_column_map'])
        fingerprint, frames = str(z['converter_fingerprint']), len(z['joint_pos'])
    if frames < 33 or not fingerprint:
        raise ValueError('Invalid evaluation training-format NPZ frame count or converter fingerprint')
    validate_training(io.BytesIO(raw), profile, frames, fingerprint)
    result = write_normalized_training(raw, target, profile, model, evaluation_only=True)
    validate_training(target, model, frames, fingerprint)
    return dict(frames=frames, source_model_sha256=digest, source_training_sha256=source_hash,
                source_format='training_npz', joint_column_map=result['joint_column_map'])


def validate_record(record):
    if record.get('converter') != CONVERTER or record.get('retarget_repository') != RETARGET_URL:
        raise ValueError('Expected an imported Dex-Retarget record')
    evidence = {}
    for name, item in record['evidence'].items():
        if name not in EVIDENCE_FILES or sha(item['path']) != item['sha256']:
            raise ValueError('Imported evidence changed: ' + name)
        evidence[name] = read_json(item['path'])
    if set(evidence) != set(EVIDENCE_FILES):
        raise ValueError('Incomplete imported Dex-Retarget evidence')
    policy = record.get('training_policy', QUALIFIED_POLICY)
    if policy not in (QUALIFIED_POLICY, EXPLORATORY_POLICY):
        raise ValueError('Invalid imported training policy')
    exploratory = policy == EXPLORATORY_POLICY
    source_profile = validate_evidence(evidence, exploratory=exploratory)
    model = read_json(ASSETS / 'model.json')
    run = evidence['run.json']
    for name in EVIDENCE_FILES[1:]:
        if record['evidence'][name]['sha256'] != run['files'].get(name):
            raise ValueError('Imported evidence disagrees with the producer receipt: ' + name)
    if ('input_sha256' in record and record['input_sha256'] != evidence['identity.json']['input_sha256']):
        raise ValueError('Imported source identity differs from Dex-Retarget receipt')
    if (sha(record['output']) != record['output_sha256']
            or record['frames'] != run['frames']
            or record['converter_fingerprint'] != run['fingerprint']):
        raise ValueError('Imported training data disagrees with Dex-Retarget receipt')
    filename = training_source(run, exploratory=exploratory)
    source_hash = run['files'][filename]
    if record.get('source_npz', 'training.npz') != filename:
        raise ValueError('Imported source file differs from the producer receipt')
    quality = evidence['quality.json']
    if record.get('grade') != training_grade(evidence, exploratory=exploratory) or record.get('quality') != quality:
        raise ValueError('Imported quality must preserve the original quality evidence')
    evaluation_only = record.get('evaluation_only', False)
    if (record.get('train_eligible') is not (evaluation_only is False)
            or record.get('split') != ('evaluation' if evaluation_only else 'train')):
        raise ValueError('Imported record has inconsistent training eligibility')
    if (filename == 'training.npz' and source_profile['model_sha256'] == model['model_sha256']
            and not evaluation_only):
        if record['output_sha256'] != source_hash or not record.get('arrays_unchanged'):
            raise ValueError('Imported training data differs from the producer file')
    else:
        key = 'source_training_sha256' if filename == 'training.npz' else 'source_motion_sha256'
        provenance = {key: source_hash, 'source_model_sha256': source_profile['model_sha256']}
        if (record.get('arrays_unchanged') is not False
                or record.get('joint_column_map') != joint_column_map(source_profile, model)
                or any(record.get(k) != v for k, v in provenance.items())):
            raise ValueError('Imported joint remapping disagrees with Dex-Retarget receipt')
        with np.load(record['output'], allow_pickle=False) as z:
            if any(str(z[k]) != v for k, v in provenance.items()):
                raise ValueError('Imported NPZ source provenance differs from its receipt')
            if filename == 'motion.npz' and (
                str(z['training_policy']) != EXPLORATORY_POLICY
                or str(z['source_quality_status']) != quality['status']
                or z['source_quality_flags'].tolist() != quality['flags']
            ):
                raise ValueError('Exploratory NPZ must preserve its source quality labels')
    with np.load(record['output'], allow_pickle=False) as z:
        marked = 'evaluation_only' in z and bool(z['evaluation_only'])
        if marked != evaluation_only:
            raise ValueError('Imported NPZ evaluation marker disagrees with its record; reimport the source')
    validate_training(record['output'], model, run['frames'], run['fingerprint'])
    return run
