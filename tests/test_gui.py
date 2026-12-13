"""The GUI loads the Lhende case, runs a small packet run and shows the results without an exception."""
import os

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

import avel

APP = os.path.join(os.path.dirname(avel.__file__), "gui.py")
CASE = os.path.join(os.path.dirname(__file__), "..", "cases", "lhende_2026", "case.toml")


def test_gui_run():
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception
    at.sidebar.radio(key="source").set_value("Case file path").run()
    at.sidebar.text_input(key="path").input(os.path.abspath(CASE)).run()
    at.sidebar.number_input(key="in:n").set_value(11)
    at.sidebar.number_input(key="in:end").set_value(4.0)
    at.sidebar.button(key="run").click().run()
    assert not at.exception
    assert at.title[0].value == "Lhende 2026"
    assert len(at.metric) == 4 + 2                     # four places, peak speed and depth
    assert len(at.tabs) == 5                           # the case has a DEM: map tab
