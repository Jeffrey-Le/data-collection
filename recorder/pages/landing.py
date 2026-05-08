from PyQt5 import QtCore, QtWidgets


class LandingPage(QtWidgets.QWidget):
    start_session_requested = QtCore.pyqtSignal()
    review_requested        = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setAlignment(QtCore.Qt.AlignCenter)
        layout.setSpacing(16)

        title = QtWidgets.QLabel("sEMG Data Collection")
        title.setStyleSheet("font-size:36px; font-weight:bold;")
        title.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(title)

        subtitle = QtWidgets.QLabel("Hand gesture recording tool")
        subtitle.setStyleSheet("font-size:15px; color:#666;")
        subtitle.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(subtitle)

        layout.addSpacing(50)

        btn_new = QtWidgets.QPushButton("Start New Session")
        btn_new.setFixedSize(300, 60)
        btn_new.setStyleSheet("font-size:18px; font-weight:bold;")
        btn_new.clicked.connect(self.start_session_requested)
        layout.addWidget(btn_new, alignment=QtCore.Qt.AlignCenter)

        btn_review = QtWidgets.QPushButton("Review Old Sessions")
        btn_review.setFixedSize(300, 60)
        btn_review.setStyleSheet("font-size:18px;")
        btn_review.clicked.connect(self.review_requested)
        layout.addWidget(btn_review, alignment=QtCore.Qt.AlignCenter)
