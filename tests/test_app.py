from streamlit.testing.v1 import AppTest


def _app():
    at = AppTest.from_file("../streamlit_app.py", default_timeout=120)
    at.run()
    return at


def test_boots_with_repo_dataset():
    at = _app()
    assert not at.exception
    assert [t.label for t in at.tabs] == [
        "1. Data",
        "2. Train and compare",
        "3. Export and verify",
        "4. Live predictor",
        "5. Feature subsets",
    ]
    assert len(at.slider) == 7  # one slider per feature
    assert any("Prediction" in s.value for s in at.markdown)


def test_live_slider_interaction_and_second_dataset():
    at = _app()
    at.slider[0].set_value(550).run()
    assert not at.exception
    at.sidebar.selectbox[0].select(list(at.sidebar.selectbox[0].options)[1]).run()
    assert not at.exception
    assert len(at.slider) == 1  # MQ2-only dataset


def test_verify_button():
    at = _app()
    next(b for b in at.button if "Compile and compare" in b.label).click().run()
    assert not at.exception
    assert any("50/50" in s.value for s in at.success)


def test_model_selection_changes_export():
    at = _app()
    sb = next(s for s in at.selectbox if s.label.startswith("Selected model"))
    sb.select([o for o in sb.options if o.startswith("ExtraTrees")][0]).run()
    assert not at.exception
    assert any("ExtraTrees" in s.value for s in at.subheader)


def test_split_mode_and_quantised_export_and_subsets():
    at = _app()
    sm = next(x for x in at.sidebar.selectbox if x.label == "Evaluation split")
    sm.select("time").run()
    assert not at.exception
    next(c for c in at.checkbox if c.label.startswith("Quantised")).check().run()
    assert not at.exception
    next(b for b in at.button if "Compile and compare" in b.label).click().run()
    assert any("50/50" in x.value for x in at.success)
    next(b for b in at.button if "Search feature subsets" in b.label).click().run()
    assert not at.exception
    assert any("Smallest subset" in x.value for x in at.markdown)


def test_avr_button_degrades_or_works():
    import shutil

    at = _app()
    btn = [b for b in at.button if "ATmega328P" in b.label]
    if shutil.which("avr-gcc"):
        btn[0].click().run()
        assert not at.exception
        assert any(m.label.startswith("Flash (avr-size)") for m in at.metric)
    else:
        assert not btn and any("avr-gcc is not installed" in i.value for i in at.info)


def test_compact_layout_option():
    at = _app()
    sb = next(s for s in at.selectbox if s.label.startswith("Selected model"))
    sb.select([o for o in sb.options if o.startswith("RandomForest")][0]).run()
    lay = next(x for x in at.selectbox if x.label == "Layout")
    lay.select("vote_code").run()
    assert not at.exception
    next(b for b in at.button if "Compile and compare" in b.label).click().run()
    assert not at.exception
    assert any("predictions identical" in x.value for x in list(at.success) + list(at.info))
