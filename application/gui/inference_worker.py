"""Runs InpaintEngine.predict() and generic background tasks on QThreads so the
UI never freezes during heavy inference or segmentation.
"""
from PIL import Image
from PyQt5 import QtCore

from inference.engine import InpaintEngine


class InferenceWorker(QtCore.QObject):
    finished = QtCore.pyqtSignal(object)  # PIL.Image
    failed = QtCore.pyqtSignal(str)

    def __init__(self, engine: InpaintEngine, image: Image.Image, mask: Image.Image):
        super().__init__()
        self.engine = engine
        self.image = image
        self.mask = mask

    @QtCore.pyqtSlot()
    def run(self):
        try:
            result = self.engine.predict(self.image, self.mask)
        except Exception as exc:  # noqa: BLE001 - surface any failure to the UI
            self.failed.emit(str(exc))
            return
        self.finished.emit(result)


class CallableWorker(QtCore.QObject):
    finished = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    @QtCore.pyqtSlot()
    def run(self):
        try:
            result = self.fn()
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))
            return
        self.finished.emit(result)


def _launch_worker(worker: QtCore.QObject, on_finished, on_failed):
    thread = QtCore.QThread()
    worker.moveToThread(thread)

    thread.started.connect(worker.run)
    worker.finished.connect(on_finished)
    worker.failed.connect(on_failed)
    worker.finished.connect(thread.quit)
    worker.failed.connect(thread.quit)
    worker.finished.connect(worker.deleteLater)
    worker.failed.connect(worker.deleteLater)
    thread.finished.connect(thread.deleteLater)

    thread.start()
    return thread, worker


def run_inference_async(engine: InpaintEngine, image: Image.Image, mask: Image.Image,
                         on_finished, on_failed):
    """Run inpainting asynchronously on a QThread."""
    return _launch_worker(InferenceWorker(engine, image, mask), on_finished, on_failed)


def run_callable_async(fn, on_finished, on_failed):
    """Run an arbitrary callable asynchronously on a QThread."""
    return _launch_worker(CallableWorker(fn), on_finished, on_failed)
