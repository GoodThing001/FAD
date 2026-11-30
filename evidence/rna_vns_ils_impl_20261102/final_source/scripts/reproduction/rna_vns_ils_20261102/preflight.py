"""Read-only CPU check of data, frozen assets and numeric environment."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
from .common import ROOT, CFG, dataset, read


def inspect(identity_root=ROOT):
    _, _, digest = dataset()
    specification = read(CFG / 'scorer.json')['TabICL']
    installed = {}
    for name in specification['numeric_environment']:
        try:
            installed[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed[name] = None
    mismatch = {name: {'expected': version, 'installed': installed[name]} for name, version in specification['numeric_environment'].items() if installed[name] != version}
    missing, changed = [], []
    expected_files = dict(read(CFG / 'source_identity.json')['files'])
    expected_files[specification['weight_path']] = specification['weight_sha256']
    for relative, expected in expected_files.items():
        path = identity_root / relative
        if not path.is_file():
            missing.append(relative)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            changed.append(relative)
    return {'status': 'READY_FOR_EXPLICIT_GPU_RUN' if not mismatch and not missing and not changed else 'ENVIRONMENT_OR_ASSETS_NOT_READY',
            'data_sha256': digest, 'environment_mismatches': mismatch, 'missing_assets': missing,
            'changed_assets': changed, 'identity_root': str(identity_root), 'python': sys.executable,
            'model_calls_added': 0, 'weights_deserialized': False, 'GPU_runtime_checked': False,
            'GPU_runtime_gate': 'device headroom and CUDA are checked only inside the explicitly launched model worker'}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--identity-root', type=Path, default=ROOT)
    args = parser.parse_args()
    result = inspect(args.identity_root.resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['status'] == 'READY_FOR_EXPLICIT_GPU_RUN' else 2)
