import keyboard
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication, QLabel

from translate_overlay.interface import worker
from translate_overlay.interface.controller import Controller
from translate_overlay.interface.overlay import FullscreenBlackOverlay
from translate_overlay.interface.translate_label import TranslateLabel
from translate_overlay.ocr import TEXT_RECOGNIZERS
from translate_overlay.translate import TRANSLATERS


@pytest.fixture
def make_overlay(qtbot, monkeypatch):
    controller = Controller()

    def create(detections, recognitions):
        detection_results = iter(detections)
        recognition_results = iter(recognitions)

        class Detector:
            def __init__(self, model_path):
                pass

            def recognize(self, image):
                return next(detection_results)

        class Recognizer:
            def __init__(self, model_path, beam_size, output_region):
                pass

            def recognize(self, image):
                return next(recognition_results)

        class Translator:
            def __init__(self, model_path, beam_size):
                pass

            def translate(self, text, target_lang, source_lang):
                return "Hallo"

            def encode_tokens(self, text):
                return [text]

            def decode_tokens(self, tokens):
                return "".join(tokens)

        monkeypatch.setattr(worker, "CRAFT", Detector)
        monkeypatch.setitem(TEXT_RECOGNIZERS, "Florence-2-base", Recognizer)
        monkeypatch.setitem(TRANSLATERS, "MADLAD-400-3B-MT", Translator)
        monkeypatch.setattr(keyboard, "add_hotkey", lambda *_: None)
        monkeypatch.setattr(keyboard, "remove_hotkey", lambda *_: None)

        with qtbot.waitSignal(controller.init_finished, timeout=5000):
            controller.init_worker(
                trd_path="",
                ocr_model_name="Florence-2-base",
                ocr_path="",
                translate_model_name="MADLAD-400-3B-MT",
                translate_path="",
                source_lang="English",
                target_lang="German",
                beam_size=1,
            )

        overlay = FullscreenBlackOverlay(controller, QApplication.primaryScreen())
        qtbot.addWidget(overlay)
        return overlay

    yield create
    controller.clean_up()


@pytest.mark.parametrize(
    ("detected_boxes", "recognitions"),
    [([], []), ([(10, 10, 130, 30)], [[]])],
    ids=["no-detected-regions", "no-recognized-text"],
)
def test_empty_selection_completes_and_allows_another_selection(
    qtbot, make_overlay, detected_boxes, recognitions
):
    overlay = make_overlay(
        detections=[detected_boxes, [(10, 10, 130, 30)]],
        recognitions=recognitions + [[("Hello", [1, 1, 100, 1, 100, 19, 1, 19])]],
    )
    selection = QPixmap(200, 100)
    selection.fill(Qt.GlobalColor.white)

    with qtbot.waitSignal(overlay.ocr_done_signal, timeout=2000) as result:
        overlay.start_ocr(selection, 35, 50)

    assert result.args == [[]]
    assert overlay.findChildren(TranslateLabel) == []
    qtbot.waitUntil(lambda: not overlay.findChildren(QLabel))

    with qtbot.waitSignal(overlay.ocr_done_signal, timeout=2000):
        overlay.start_ocr(selection, 35, 50)

    assert [label.text() for label in overlay.findChildren(TranslateLabel)] == ["Hello"]


def test_labels_match_selection_and_short_translation_can_be_toggled_and_copied(
    qtbot, make_overlay
):
    overlay = make_overlay(
        detections=[[
            (120, 10, 240, 30),
            (120, 31, 240, 51),
            (120, 52, 240, 72),
            (20, 200, 100, 220),
        ]],
        recognitions=[[
            ("Hello", [1, 1, 100, 1, 100, 19, 1, 19]),
            ("Noise", [125, 2, 140, 2, 140, 16, 125, 16]),
            ("second line", [1, 24, 100, 24, 100, 42, 1, 42]),
            ("third line", [1, 47, 100, 47, 100, 65, 1, 65]),
            ("Separate", [1, 70, 70, 70, 70, 88, 1, 88]),
        ]],
    )
    selection = QPixmap(300, 230)
    selection.fill(Qt.GlobalColor.white)

    with qtbot.waitSignal(overlay.ocr_done_signal, timeout=2000):
        overlay.start_ocr(selection, 35, 50)

    labels = {(label.x(), label.y()): label for label in overlay.findChildren(TranslateLabel)}
    assert {position: label.text() for position, label in labels.items()} == {
        (155, 60): "Hello",
        (155, 81): "second line",
        (155, 102): "third line",
        (55, 250): "Separate",
    }

    first, second, third = (labels[(155, y)] for y in (60, 81, 102))
    qtbot.mouseClick(first, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: first.text() == "Hallo")
    assert [label.text() for label in (first, second, third)] == ["Hallo", "", ""]

    qtbot.mouseClick(first, Qt.MouseButton.LeftButton)
    assert [label.text() for label in (first, second, third)] == ["Hello", "second line", "third line"]

    qtbot.mouseClick(first, Qt.MouseButton.RightButton)
    assert QApplication.clipboard().text() == "Hello second line third line"
    qtbot.waitUntil(lambda: first.text() == "Hello")
