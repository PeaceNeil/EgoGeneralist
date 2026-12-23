"""Read-only preflight; imports are not a substitute for a real GPU smoke run."""
import argparse
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', action='store_true')
    parser.add_argument('--require-cuda', action='store_true')
    args = parser.parse_args()
    report = {'python': sys.version.split()[0], 'packages': {}, 'imports': {}, 'errors': []}
    files = ['requirements.txt']
    if args.training:
        files.append('requirements-training.txt')
    for name in files:
        for line in (ROOT / name).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith(('#', '-r')):
                continue
            req = Requirement(line)
            if req.marker and not req.marker.evaluate():
                continue
            try:
                version = importlib.metadata.version(req.name)
                report['packages'][req.name] = version
                if version not in req.specifier:
                    report['errors'].append(f'{req.name}=={version} does not satisfy {req.specifier}')
            except importlib.metadata.PackageNotFoundError:
                report['errors'].append(f'Missing package: {req.name}')
    modules = ['torch', 'torchvision', 'transformers', 'diffusers', 'peft',
               'accelerate', 'decord', 'av', 'h5py', 'cv2', 'moviepy.editor']
    if args.training:
        modules += ['deepspeed', 'tensorboard']
    for name in modules:
        try:
            module = importlib.import_module(name)
            report['imports'][name] = 'passed'
            if name == 'torch':
                report['torch'] = module.__version__
                report['cuda_available'] = module.cuda.is_available()
                report['cuda_device_count'] = module.cuda.device_count()
                if args.require_cuda and not report['cuda_available']:
                    report['errors'].append('CUDA unavailable')
            if name == 'torchvision':
                # Importing torchvision alone may not catch mismatched compiled ops.
                import torch
                module.ops.nms(torch.zeros((0, 4)), torch.zeros(0), 0.5)
        except Exception as error:
            report['imports'][name] = f'{type(error).__name__}: {error}'
            report['errors'].append(f'Import/runtime probe failed: {name}')
    report['passed'] = not report['errors']
    print(json.dumps(report, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
