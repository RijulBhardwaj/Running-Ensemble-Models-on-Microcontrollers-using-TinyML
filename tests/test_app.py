from streamlit.testing.v1 import AppTest


def _app():
    at = AppTest.from_file("../streamlit_app.py", default_timeout=120)
    at.run()
    return at


def test_boots_with_repo_dataset():
    at = _app()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["1. Data", "2. Train and compare", "3. Export and verify", "4. Live predictor"]
    assert len(at.slider) == 7  # one slider per feature
    assert any("Prediction" in s.value for s in at.success)


def test_live_slider_interaction_and_second_dataset():
    at = _app()
    at.slider[0].set_value(550).run()
    assert not at.exception
    at.sidebar.selectbox[0].select(list(at.sidebar.selectbox[0].options)[1]).run()
    assert not at.exception
    assert len(at.slider) == 1  # MQ2-only dataset


def test_verify_button():
    at = _app()
    next(b for b in at.button if "Compile" in b.label).click().run()
    assert not at.exception
    assert any("50/50" in s.value for s in at.success)


def test_model_selection_changes_export():
    at = _app()
    sb = next(s for s in at.selectbox if s.label.startswith("Selected model"))
    sb.select([o for o in sb.options if o.startswith("ExtraTrees")][0]).run()
    assert not at.exception
    assert any("ExtraTrees" in s.value for s in at.subheader)
