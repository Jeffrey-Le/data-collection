import time
from PyQt5 import QtWidgets

GESTURE_SETS = [
    "OpenClose",
    "PinchGrasp",
    "ThumbsUpDownThumbRotationSCWCWP",
    "FingerIndividuation",
]


class SessionSetupDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("New Recording Session")
        self.setFixedWidth(380)
        self._build_ui()

    def _build_ui(self):
        layout = QtWidgets.QFormLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        self.field_user = QtWidgets.QLineEdit("kaich")
        layout.addRow("Participant ID", self.field_user)

        side_widget = QtWidgets.QWidget()
        side_layout = QtWidgets.QHBoxLayout(side_widget)
        side_layout.setContentsMargins(0, 0, 0, 0)
        self.radio_left  = QtWidgets.QRadioButton("Left")
        self.radio_right = QtWidgets.QRadioButton("Right")
        self.radio_left.setChecked(True)
        side_layout.addWidget(self.radio_left)
        side_layout.addWidget(self.radio_right)
        side_layout.addStretch()
        layout.addRow("Hand side", side_widget)

        self.field_session = QtWidgets.QLineEdit(self._make_label("left"))
        layout.addRow("Session label", self.field_session)
        self.radio_left.toggled.connect(
            lambda checked: self.field_session.setText(
                self._make_label("left" if checked else "right")
            )
        )

        self.combo_gesture = QtWidgets.QComboBox()
        self.combo_gesture.addItems(GESTURE_SETS)
        layout.addRow("Gesture set", self.combo_gesture)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Cancel | QtWidgets.QDialogButtonBox.Ok
        )
        buttons.button(QtWidgets.QDialogButtonBox.Ok).setText("Start")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def _make_label(self, side: str) -> str:
        return f"session_{int(time.time())}_{side}"

    def get_session_info(self) -> dict | None:
        if self.exec_() == QtWidgets.QDialog.Accepted:
            return {
                "user":    self.field_user.text().strip() or "unknown",
                "session": self.field_session.text().strip() or self._make_label("left"),
                "side":    "left" if self.radio_left.isChecked() else "right",
                "stage":   self.combo_gesture.currentText(),
            }
        return None
