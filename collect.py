import multiprocessing as mp
from PyQt5 import QtWidgets

from recorder.app import RecordingPage
from recorder.pages.landing import LandingPage
from recorder.pages.participant import ParticipantInfoPage
from recorder.review import ReviewPage
from recorder.session import SESSIONS_DIR


class MainWindow(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("sEMG Data Collection")

        self._stack       = QtWidgets.QStackedWidget()
        self._landing     = LandingPage()
        self._participant = ParticipantInfoPage()
        self._recording   = RecordingPage(cam_index=1, fps=21.1)
        self._review      = ReviewPage(SESSIONS_DIR)

        self._stack.addWidget(self._landing)      # 0
        self._stack.addWidget(self._participant)  # 1
        self._stack.addWidget(self._recording)    # 2
        self._stack.addWidget(self._review)       # 3

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._stack)

        self._landing.start_session_requested.connect(
            lambda: self._stack.setCurrentIndex(1)
        )
        self._landing.review_requested.connect(self._open_review)

        self._participant.back_requested.connect(self._go_to_landing)
        self._participant.info_confirmed.connect(self._on_participant_confirmed)

        self._recording.session_finished.connect(self._go_to_landing)
        self._recording.recording_saved.connect(self._review.refresh)
        self._recording.review_requested.connect(self._open_review)

        self._review_origin = 0
        self._review.back_requested.connect(self._back_from_review)

    def _go_to_landing(self):
        self._recording.reset_for_new_session()
        self._participant.reset()
        self._stack.setCurrentIndex(0)

    def _on_participant_confirmed(self, info: dict):
        self._recording.set_participant(info)
        self._stack.setCurrentIndex(2)

    def _open_review(self):
        self._review_origin = self._stack.currentIndex()
        self._stack.setCurrentIndex(3)

    def _back_from_review(self):
        self._stack.setCurrentIndex(self._review_origin)

    def closeEvent(self, event):
        self._recording.close()
        super().closeEvent(event)


def main():
    mp.freeze_support()
    app = QtWidgets.QApplication([])
    w = MainWindow()
    w.showMaximized()
    app.exec_()


if __name__ == "__main__":
    main()
