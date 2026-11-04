"""EN | JP (studio/i18n.py): the screen follows the switch, the code keeps English, nothing fires on a switch."""
import socket

import pytest

viser = pytest.importorskip("viser")

from studio import i18n
from studio.ja_catalog import JA


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def ui():
    server = viser.ViserServer(host="127.0.0.1", port=_free_port())
    lang = i18n.Language(server)
    yield server, lang
    server.stop()


def test_tr_and_ja_of():
    t = i18n.tr("{en} [{t}]", "{ja} ［{tj}］", en="Arm", t="record", ja="腕", tj="記録")
    assert str(t) == "Arm [record]" and t.ja == "腕 ［記録］"
    assert i18n.ja_of("STOP robot") == JA["STOP robot"]
    assert i18n.ja_of("not in the catalog") == "not in the catalog"
    assert i18n.ja_of("**Status:** preview is playing") == "**状態：** " + JA["preview is playing"]


def test_labels_hints_tabs_and_markdown_follow_the_switch(ui):
    server, lang = ui
    g = server.gui
    tabs = g.add_tab_group()
    with tabs.add_tab("Build"):
        b = g.add_button("STOP robot", hint="Releases the arms smoothly over 3 s")
        md = g.add_markdown("**Status:** ready")
    lang.set("ja")
    assert b._impl.props.label == JA["STOP robot"] and b._impl.props.hint == JA["Releases the arms smoothly over 3 s"]
    assert md._impl.props._markdown == JA["**Status:** ready"] and tabs._tab_labels == (JA["Build"],)
    assert b.label == "STOP robot"                         # the code still reads English
    md.content = "preview is playing"                      # set while JP: shown in JP, read back in English
    assert md._impl.props._markdown == JA["preview is playing"] and md.content == "preview is playing"
    lang.set("en")
    assert b._impl.props.label == "STOP robot" and tabs._tab_labels == ("Build",)
    assert md._impl.props._markdown == "preview is playing"
    late = g.add_button("Save")                            # made after a switch: follows the current language
    lang.set("ja")
    assert late._impl.props.label == JA["Save"]


def test_options_show_japanese_but_the_code_keeps_english(ui):
    server, lang = ui
    dd = server.gui.add_dropdown("Pick with", ["auto", "right", "left"], initial_value="left")
    bg = server.gui.add_button_group("Reset", ["New sequence", "View"])
    lang.set("ja")
    assert dd._impl.props.options == (JA["auto"], JA["right"], JA["left"]) and dd._impl.value == JA["left"]
    assert dd.value == "left" and dd.options == ("auto", "right", "left")
    assert bg._impl.props.options == (JA["New sequence"], JA["View"]) and bg.options == ("New sequence", "View")
    dd.value = "right"                                     # the code writes English
    assert dd._impl.value == JA["right"] and dd.value == "right"
    lang.set("en")
    assert dd._impl.value == "right" and dd._impl.props.options == ("auto", "right", "left")


def test_a_switch_fires_no_callbacks(ui):
    """viser runs on_update / on_click when a value is assigned; a language switch must not (it would act)."""
    server, lang = ui
    fired = []
    dd = server.gui.add_dropdown("Arm", ["right", "left"], initial_value="left")
    bg = server.gui.add_button_group("Language", ["EN", "JP"])
    dd.on_update(lambda _: fired.append("dropdown"))
    bg.on_click(lambda _: fired.append("button group"))
    for code in ("ja", "en", "ja", "en"):
        lang.set(code)
    assert fired == [] and dd.value == "left"


def test_every_catalog_entry_is_japanese_text():
    assert all(isinstance(k, str) and isinstance(v, str) and v for k, v in JA.items())


def test_everything_sent_to_a_browser_can_be_encoded(ui):
    """viser sends props with msgspec, which refuses str subclasses (i18n.Text): only plain str may reach it."""
    import msgspec
    server, lang = ui
    g = server.gui
    pair = i18n.tr("{n} [record]", "{n} ［記録］", n="Arm")
    b = g.add_button(pair, hint=i18n.Text("hint", "ヒント"))
    md = g.add_markdown(i18n.Text("**Status:** ok", "**状態：** OK"))
    for code in ("en", "ja", "en"):
        lang.set(code)
        b.label = i18n.tr("{n} [changed]", "{n} ［変更］", n="Arm")
        md.content = i18n.Text("done", "完了")
        for h in (b, md):
            for k, v in vars(h._impl.props).items():
                assert type(v) is not i18n.Text, (code, k)
                msgspec.msgpack.encode(v)
