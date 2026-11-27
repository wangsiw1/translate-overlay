# Repository Guidelines

## Project Structure

`translate_overlay/__main__.py` launches the PySide6 desktop app. Within `translate_overlay/`, `interface/` contains the main window, screen overlay, and Qt workers that run inference. For each selection, `text_region_detect/` locates text regions, `ocr/` reads them, and `translate/` translates the recognized text on request. Shared ONNX decoding and text-splitting logic live in `utils/`. Screenshots and demo GIFs for the README live in `images/`.

## Build and Development Commands

Run these commands from the repository root in an active Python virtual environment.

- `python -m pip install -r requirements.txt` installs the pinned runtime dependencies.
- `python -m translate_overlay` opens the main window.
- `python -m compileall -q translate_overlay` checks Python syntax without loading models.
- For a standalone build, install PyInstaller with `python -m pip install pyinstaller`, then run `pyinstaller --noconfirm --onefile --windowed translate_overlay/__main__.py`. This is the command in `pyinstaller_build`. The executable lands in `dist/`.

## Coding Style and Naming

Use four-space indentation, `snake_case` for modules and functions, `PascalCase` for classes, and `UPPER_CASE` for constants. Follow the surrounding code's formatting. The repository has no configured formatter or linter.

When adding an OCR or translation model, subclass the corresponding base class from the package's `base.py`. Place the implementation in its own module and register the class in the package's `__init__.py` so it appears in the model selector.

## Testing

The repository has no automated test suite or coverage target. Use a manual smoke test for changes to the overlay or model pipeline.

1. Follow the model file lists in [README.md](README.md#models). Select separate folders for CRAFT, Florence-2, and a translator. Choose the target language and screen, then click **Start**.
2. When **Stop** appears, press `Alt+F9` and drag over horizontal printed text. Confirm the OCR label appears over the source text.
3. Click the label to translate it. Click again to restore the original, then right-click and paste elsewhere to verify copying.

## Commits and Pull Requests

Use a short, lowercase commit subject that describes the change, as in `add text label grouping`. In a pull request, describe the user-visible effect and how you verified it. Link a related issue when applicable and include a screenshot or GIF for visible overlay changes.

## Response Output Format

The response output of the conversation should use a hierarchical indented structured format, except in cases where it is clearly not applicable: (limited only to answers within the conversation; must not be applied to other content outputs such as documents)

- Except for the innermost indentation level, the text at each outer indentation level should summarize the core content of the next level (rather than merely providing structural levels like most traditional subsection titles, without involving the core information within the subsection). Ensure that readers can selectively read the content of deeper indentation levels according to their own level of understanding, without missing the core information.
