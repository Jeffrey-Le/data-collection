"""Minimal no-OpenGL review page used by collect_wilor.py."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PyQt5 import QtCore, QtWidgets


class ReviewPage(QtWidgets.QWidget):
    back_requested = QtCore.pyqtSignal()

    def __init__(self, sessions_dir: Path, parent=None):
        super().__init__(parent)
        self._sessions_dir = Path(sessions_dir)

        layout = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        back = QtWidgets.QPushButton('← Back')
        back.clicked.connect(self.back_requested)
        top.addWidget(back)
        title = QtWidgets.QLabel('Saved sessions — no-OpenGL mode')
        title.setStyleSheet('font-size:14px; font-weight:bold;')
        top.addWidget(title)
        top.addStretch()
        layout.addLayout(top)

        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(['Session file', 'Modified'])
        layout.addWidget(self.tree, 1)

        note = QtWidgets.QLabel(
            '3D playback is disabled in the WiLoR launcher to avoid platform '
            'OpenGL context failures. Saved 20-angle labels are unchanged.'
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        self.refresh()

    def refresh(self):
        self.tree.clear()
        if not self._sessions_dir.exists():
            return
        files = sorted(
            self._sessions_dir.rglob('*.hdf5'),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for path in files:
            modified = datetime.fromtimestamp(path.stat().st_mtime).strftime(
                '%Y-%m-%d %H:%M'
            )
            item = QtWidgets.QTreeWidgetItem(
                [str(path.relative_to(self._sessions_dir)), modified]
            )
            item.setToolTip(0, str(path))
            self.tree.addTopLevelItem(item)
