"""README.html (the user guide in the release zip) must match README.md."""

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_readme_html_is_up_to_date():
    pytest.importorskip("markdown")
    spec = importlib.util.spec_from_file_location("build_guide", ROOT / "tools" / "build_guide.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    current = (ROOT / "README.html").read_text(encoding="utf-8")
    assert current == mod.build(), "README.html is out of date: run  python tools/build_guide.py"
    assert (ROOT / "src" / "spectrafit" / "data" / "README.html").read_text(encoding="utf-8") == current


def test_folded_sections_are_formatted():
    """Text inside <details> must not show Markdown signs such as ** or `."""
    html = (ROOT / "README.html").read_text(encoding="utf-8")
    folded = re.findall(r"<details>(.*?)</details>", html, re.S)
    assert len(folded) == (ROOT / "README.md").read_text(encoding="utf-8").count("<details>")
    for part in folded:
        text = re.sub(r"<(pre|code)\b.*?</\1>", "", part, flags=re.S)
        assert "**" not in text and "`" not in text and "](" not in text


def test_guide_is_found_from_the_source_folder():
    pytest.importorskip("qtpy")
    from spectrafit.napari_plugin.widget import find_guide

    path = find_guide()
    assert path is not None and path.name == "README.html"


def test_guide_button_opens_the_guide(monkeypatch):
    napari = pytest.importorskip("napari")
    napari.qt.get_qapp()
    from qtpy.QtGui import QDesktopServices

    from spectrafit.napari_plugin.widget import SpectraFitWidget

    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile()) or True)
    viewer = napari.Viewer(show=False)
    try:
        SpectraFitWidget(viewer)._open_guide()
    finally:
        viewer.close()
    assert opened and opened[0].endswith("README.html")
