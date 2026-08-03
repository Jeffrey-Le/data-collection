#!/usr/bin/env python3
from __future__ import annotations

import os
import platform
import sys
from pathlib import Path


def main():
    repo = Path(__file__).resolve().parent
    root = Path(
        os.environ.get('WILOR_ROOT', str(repo.parent / 'WiLoR'))
    ).expanduser().resolve()

    print('Platform:', platform.platform())
    print('Python:', sys.version.replace('\n', ' '))
    print('data-collection:', repo)
    print('WiLoR root:', root)

    required = [
        root / 'pretrained_models' / 'detector.pt',
        root / 'pretrained_models' / 'wilor_final.ckpt',
        root / 'pretrained_models' / 'model_config.yaml',
        root / 'mano_data' / 'mano_mean_params.npz',
        root / 'mano_data' / 'MANO_RIGHT.pkl',
    ]
    for path in required:
        print(('OK      ' if path.exists() else 'MISSING '), path)

    modules = [
        'numpy', 'cv2', 'PyQt5', 'torch', 'torchvision',
        'pytorch_lightning', 'ultralytics', 'smplx', 'yacs', 'timm',
        'einops', 'chumpy', 'mediapipe', 'pyqtgraph',
    ]
    for name in modules:
        try:
            module = __import__(name)
            print('IMPORT OK    ', name, getattr(module, '__version__', ''))
        except Exception as exc:
            print('IMPORT FAILED', name, repr(exc))

    try:
        import torch
        print('CUDA available:', torch.cuda.is_available())
        mps = bool(
            hasattr(torch.backends, 'mps')
            and torch.backends.mps.is_available()
        )
        print('MPS available:', mps)
        print('Requested device:', os.environ.get('WILOR_DEVICE', 'auto'))
    except Exception as exc:
        print('Device check failed:', repr(exc))

    try:
        import cv2
        if sys.platform == 'darwin':
            backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
        elif sys.platform.startswith('linux'):
            backends = [cv2.CAP_V4L2, cv2.CAP_ANY]
        else:
            backends = [cv2.CAP_ANY]
        found = []
        for backend in backends:
            for index in range(6):
                cap = cv2.VideoCapture(index, backend)
                ok, frame = cap.read() if cap.isOpened() else (False, None)
                cap.release()
                if ok and frame is not None:
                    found.append((index, int(backend), frame.shape))
        print('Usable cameras:', found or 'none')
    except Exception as exc:
        print('Camera probe failed:', repr(exc))


if __name__ == '__main__':
    main()
