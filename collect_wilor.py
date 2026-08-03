"""Launch the data-collection UI with WiLoR and no OpenGL widgets."""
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
from recorder.review_wilor import ReviewPage

# collect.MainWindow resolves these module globals when instantiated.
original_app.RecordingPage = RecordingPage
original_app.ReviewPage = ReviewPage

if __name__ == '__main__':
    original_app.main()
