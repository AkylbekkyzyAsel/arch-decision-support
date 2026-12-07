from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


def test_full_flow_demo_mode(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # runs/ is written here, not into the project
    monkeypatch.syspath_prepend(str(ROOT))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception, at.exception

    at.selectbox(key="provider").select("demo").run()
    at.selectbox(key="selected_example_id").select("booking_resilient").run()
    next(b for b in at.button if b.label == "Load example").click().run()
    next(b for b in at.button if "Save requirements" in b.label).click().run()
    assert at.session_state["requirements"]["scenario_id"] == "booking_resilient_v1"

    next(b for b in at.button if "Generate & evaluate" in b.label).click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert at.session_state["run"]["demo_mode"]
    assert len(at.tabs) == 6

    next(b for b in at.button if "consistency" in b.label).click().run()
    assert not at.exception and at.session_state["consistency"]["runs"] == 3
    next(b for b in at.button if "baseline" in b.label).click().run()
    assert not at.exception and at.session_state["run"]["baseline"]
    next(b for b in at.button if "model comparison" in b.label).click().run()
    assert not at.exception and len(at.session_state["comparison"]["runs"]) == 1

    at.slider(key="w_scalability").set_value(0).run()
    assert not at.exception, at.exception
    assert len(list((tmp_path / "runs").glob("*.json"))) == 2  # main run + comparison run
