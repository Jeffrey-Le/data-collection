"""Launch the data-collection UI with WiLoR.

Linux and Windows use the original interactive OpenGL mesh and full session
review by default. macOS keeps the stable CPU/no-OpenGL path by default.
Set WILOR_USE_OPENGL=0 or 1 to override the platform default.
"""
from __future__ import annotations

import os
import sys

# WiLoR's model imports renderer modules, but this integration never creates
# their off-screen renderers. Keep PyOpenGL backend selection out of the app.
os.environ.pop('PYOPENGL_PLATFORM', None)

if sys.platform == 'darwin':
    # Allow unsupported MPS operations to fall back to CPU when possible.
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    os.environ.setdefault('WILOR_ALLOW_CPU', '1')

# Keep the corrected, tested thumb convention unless explicitly overridden.
os.environ.setdefault('WILOR_THUMB_CONVENTION', 'umetrack')

import collect as original_app
from recorder.app_wilor import RecordingPage

_default_opengl = '0' if sys.platform == 'darwin' else '1'
_use_opengl = os.environ.get('WILOR_USE_OPENGL', _default_opengl) == '1'

if _use_opengl:
    # The original review page already replays video, 20-angle mesh, and EMG.
    # It is pose-backend agnostic, so it works for both MediaPipe and WiLoR
    # sessions as long as the HDF5/session schema is unchanged.
    from recorder.review import ReviewPage
    print('[UI] Full interactive session review enabled')
else:
    from recorder.review_wilor import ReviewPage
    print('[UI] No-OpenGL session browser enabled')

# collect.MainWindow resolves these module globals when instantiated.
original_app.RecordingPage = RecordingPage
original_app.ReviewPage = ReviewPage

if __name__ == '__main__':
    original_app.main()
