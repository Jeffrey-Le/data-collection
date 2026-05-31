from PyQt5 import QtCore, QtWidgets


class ParticipantInfoPage(QtWidgets.QWidget):
    info_confirmed = QtCore.pyqtSignal(dict)
    back_requested = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self):
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        step_bar = QtWidgets.QLabel("Step 1 of 2 — Participant Information")
        step_bar.setStyleSheet(
            "font-size:12px; color:#888; padding:8px 16px;"
            "background:#f5f5f5; border-bottom:1px solid #ddd;"
        )
        outer.addWidget(step_bar)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)

        card = QtWidgets.QWidget()
        card.setMaximumWidth(520)
        form = QtWidgets.QFormLayout(card)
        form.setContentsMargins(48, 48, 48, 48)
        form.setSpacing(18)
        form.setLabelAlignment(QtCore.Qt.AlignRight)

        title = QtWidgets.QLabel("Participant Information")
        title.setStyleSheet("font-size:24px; font-weight:bold; margin-bottom:8px;")
        form.addRow(title)

        self.field_id = QtWidgets.QLineEdit()
        self.field_id.setPlaceholderText("e.g. P001")
        self.field_id.setFixedHeight(36)
        self.field_id.textChanged.connect(self._update_begin_state)
        form.addRow("Participant ID", self.field_id)

        self.field_age = QtWidgets.QSpinBox()
        self.field_age.setRange(18, 99)
        self.field_age.setValue(25)
        self.field_age.setFixedHeight(36)
        form.addRow("Age", self.field_age)

        gender_w = QtWidgets.QWidget()
        gender_l = QtWidgets.QHBoxLayout(gender_w)
        gender_l.setContentsMargins(0, 0, 0, 0)
        self.radio_male   = QtWidgets.QRadioButton("Male")
        self.radio_female = QtWidgets.QRadioButton("Female")
        self.radio_other  = QtWidgets.QRadioButton("Other")
        self.radio_male.setChecked(True)
        gender_l.addWidget(self.radio_male)
        gender_l.addWidget(self.radio_female)
        gender_l.addWidget(self.radio_other)
        gender_l.addStretch()
        form.addRow("Gender", gender_w)

        hand_w = QtWidgets.QWidget()
        hand_l = QtWidgets.QHBoxLayout(hand_w)
        hand_l.setContentsMargins(0, 0, 0, 0)
        self.radio_right = QtWidgets.QRadioButton("Right")
        self.radio_left  = QtWidgets.QRadioButton("Left")
        self.radio_right.setChecked(True)
        hand_l.addWidget(self.radio_right)
        hand_l.addWidget(self.radio_left)
        hand_l.addStretch()
        form.addRow("Dominant hand", hand_w)

        self.check_consent = QtWidgets.QCheckBox(
            "I have read the information sheet and consent to participate."
        )
        self.check_consent.toggled.connect(self._update_begin_state)
        form.addRow("", self.check_consent)

        btn_row = QtWidgets.QWidget()
        btn_l   = QtWidgets.QHBoxLayout(btn_row)
        btn_l.setContentsMargins(0, 16, 0, 0)

        btn_back = QtWidgets.QPushButton("← Back")
        btn_back.setFixedHeight(40)
        btn_back.clicked.connect(self.back_requested)
        btn_l.addWidget(btn_back)

        btn_l.addStretch()

        self.btn_begin = QtWidgets.QPushButton("Begin Session →")
        self.btn_begin.setFixedHeight(40)
        self.btn_begin.setEnabled(False)
        self.btn_begin.setStyleSheet("font-weight:bold;")
        self.btn_begin.clicked.connect(self._on_begin)
        btn_l.addWidget(self.btn_begin)

        form.addRow(btn_row)

        wrapper = QtWidgets.QWidget()
        wrap_l  = QtWidgets.QHBoxLayout(wrapper)
        wrap_l.addStretch()
        wrap_l.addWidget(card)
        wrap_l.addStretch()
        scroll.setWidget(wrapper)
        outer.addWidget(scroll, 1)

    def _update_begin_state(self):
        self.btn_begin.setEnabled(
            bool(self.field_id.text().strip()) and self.check_consent.isChecked()
        )

    def _on_begin(self):
        if self.radio_male.isChecked():
            gender = "male"
        elif self.radio_female.isChecked():
            gender = "female"
        else:
            gender = "other"
        self.info_confirmed.emit({
            "participant_id": self.field_id.text().strip(),
            "age":            self.field_age.value(),
            "gender":         gender,
            "handedness":     "right" if self.radio_right.isChecked() else "left",
        })

    def reset(self):
        self.field_id.clear()
        self.field_age.setValue(25)
        self.radio_male.setChecked(True)
        self.radio_right.setChecked(True)
        self.check_consent.setChecked(False)
        self.btn_begin.setEnabled(False)
