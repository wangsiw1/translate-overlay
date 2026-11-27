import pytest

from translate_overlay.translate.gemma3 import Gemma3Translator
from translate_overlay.translate.gemma3n import Gemma3nTranslator


@pytest.mark.parametrize("translator_type", [Gemma3Translator, Gemma3nTranslator])
@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ('{"translation": "Hallo!"}', "Hallo!"),
        ('```json\n{"translation": "Hallo!"}\n```', "Hallo!"),
        ('```JSON\n{"translation": "Use ``` here."}\n```', "Use ``` here."),
        ("```json[]```", "Translation failed"),
        ('```json{"translation": null}```', "Translation failed"),
    ],
)
def test_gemma_parses_translation_without_loading_weights(translator_type, response, expected):
    translator = translator_type.__new__(translator_type)
    assert translator._parse_response(response) == expected
