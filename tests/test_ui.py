from streamlit.testing.v1 import AppTest


def test_starter_app_runs_placeholder_graph():
    at = AppTest.from_file("../ui/app.py", default_timeout=60).run()
    assert not at.exception
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert at.subheader, "recommendation headline should render"
