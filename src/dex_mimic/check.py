"""Check the robot model and report optional runtime dependencies."""
import importlib.metadata
import json
import shutil
from xml.etree import ElementTree

from dex_mimic.common import sha
from dex_mimic.paths import ASSETS, model_mjcf


def check_assets(assets):
    checks = {name: (assets / name).is_file() for name in ('model.json', 'LICENSE', 'CHANGES.md')}
    errors = []
    if not checks['model.json']:
        return checks, errors
    try:
        import mujoco

        manifest = json.loads((assets / 'model.json').read_text())
        xml = model_mjcf(manifest, assets)
        checks['xml_hash_matches_manifest'] = xml.is_file() and sha(xml) == manifest['model_sha256']
        if 'urdf' in manifest:
            urdf = assets / manifest['urdf']
            meshes = {mesh.attrib['filename'] for mesh in ElementTree.parse(urdf).iter('mesh')}
            checks['urdf_hash_matches_manifest'] = sha(urdf) == manifest['urdf_sha256']
            missing = sorted(mesh for mesh in meshes if not (urdf.parent / mesh).is_file())
            checks['urdf_meshes_available'] = not missing
            errors.extend(f'Missing URDF mesh: {mesh}' for mesh in missing)
        model = mujoco.MjModel.from_xml_path(str(xml))
        joints = [model.joint(int(joint)).name for joint in model.actuator_trnid[:, 0]]
        checks['mjcf_loads'] = True
        checks['actuator_joint_order_matches_manifest'] = joints == manifest['joint_names']
    except (ImportError, OSError, ValueError, KeyError, TypeError, ElementTree.ParseError) as error:
        errors.append(str(error))
    return checks, errors


def main():
    versions = {}
    for name in ('numpy', 'torch', 'mujoco', 'mujoco-warp', 'warp-lang', 'mjlab', 'onnx', 'onnxruntime', 'rclpy'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = 'not installed'
    checks, errors = check_assets(ASSETS)
    passed = all(checks.values()) and not errors
    print(json.dumps(dict(passed=passed, versions=versions, assets=str(ASSETS), checks=checks, errors=errors,
                          nvidia_smi=shutil.which('nvidia-smi'), ffmpeg=shutil.which('ffmpeg')),indent=2))
    return int(not passed)


if __name__ == '__main__':
    raise SystemExit(main())
