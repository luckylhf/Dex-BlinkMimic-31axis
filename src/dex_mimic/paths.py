"""Project paths and the fallback for robot assets installed by a wheel."""
import os
from pathlib import Path
import sysconfig

ROOT = Path(os.environ.get('DEX_MIMIC_ROOT', Path.cwd())).expanduser().resolve()


def asset_directory():
    if override := os.environ.get('DEX_ASSETS'):
        return Path(override).expanduser().resolve()
    checkout = ROOT / 'assets/dex_evt'
    share = Path('share/dex-mimic/dex_evt')
    installed = (
        Path(sysconfig.get_path('data')) / share,
        Path(sysconfig.get_path('data', sysconfig.get_preferred_scheme('user'))) / share,
        Path(__file__).resolve().parents[1] / share,
    )
    return next((path for path in (checkout, *installed) if (path / 'model.json').is_file()), checkout)


ASSETS = asset_directory()


def model_mjcf(manifest, assets=ASSETS):
    return assets / manifest.get('mjcf', 'mjcf/dex_29.xml')
