import sys

# torch must be imported before PyQt5 (directly or transitively via
# gui.main_window) -- importing them in the other order crashes on Windows
# with "OSError: [WinError 1114] DLL initialization routine failed" due to a
# conflict between PyQt5's bundled Qt DLLs and torch's c10.dll.
import torch  # noqa: F401

from PyQt5 import QtCore, QtWidgets

from gui.main_window import MainWindow
from gui.theme import STYLESHEET


def main():
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)

    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("PaintnRemove")
    app.setStyleSheet(STYLESHEET)

    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
