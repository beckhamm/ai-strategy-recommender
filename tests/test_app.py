from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_app_renders_a_recommendation():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert at.subheader[0].value.startswith("Recommended: ")


def test_paper_based_lab_gets_foundations_first():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.select_slider[0].set_value(0)  # LIS maturity: paper
    at.slider[0].set_value(10)        # digitized %
    at.slider[1].set_value(15)        # data quality
    at.run()
    assert at.subheader[0].value == "Recommended: Foundations first"
