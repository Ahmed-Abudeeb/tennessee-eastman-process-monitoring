"""Smoke test: the dashboard runs on the bundled demo data, for every scenario, with the committed models."""
import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")
os.environ["TEP_DEMO"] = "1"  # always use the committed demo slice, even if full data is prepared


def run_at(fault: int, sample: int) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    at.sidebar.selectbox[0].set_value(fault).run()
    at.sidebar.slider[0].set_value(sample).run()
    assert not at.exception, at.exception
    return at


def banner(at: AppTest) -> str:
    return "alarm" if at.error else "warning" if at.warning else "normal"


@pytest.mark.parametrize("fault", range(21))
def test_dashboard_runs_for_every_scenario(fault):
    run_at(fault, 700)


def test_normal_run_has_no_alarm():
    assert banner(run_at(0, 700)) == "normal"


def test_step_fault_raises_statistical_alarm_with_correct_diagnosis():
    at = run_at(1, 700)
    assert banner(at) == "alarm"
    assert "IDV(1)" in at.error[0].value


def test_masked_fault_raises_classifier_warning():
    # IDV(5) is compensated by the control loop: statistics return to normal, the classifier still sees it
    at = run_at(5, 700)
    assert banner(at) == "warning"
    assert "IDV(5)" in at.warning[0].value
