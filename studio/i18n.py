"""EN | JP for the editor's panel (studio/editor.py and the tabs it hosts).

The code keeps building its GUI in English. `Language(server)` wraps viser's `add_*` calls so that every
label, hint, folder, tab, option list and markdown text is shown in the current language, now and whenever
the language switches (`set("ja")` / `set("en")`). The Japanese comes from `ja_catalog.JA`, keyed by the
exact English text; text that is not in it stays English.

Option lists (dropdowns, button groups) are shown translated, but the code keeps reading and writing the
English values: `handle.value`, `handle.options` and the click / update events all see English.

Dynamic text (built at run time from values) is translated with `tr(en, ja)`: the English and Japanese
templates side by side, formatted with the same values.
"""
import threading
import weakref
from typing import Callable, Dict, List, Optional

from studio.ja_catalog import JA, PATTERNS

LANGS = ("en", "ja")
_TEXT_PROPS = ("label", "hint", "content", "title")
_OPTION_KINDS = ("add_dropdown", "add_button_group")


class Text(str):
    """An English string that knows its Japanese version (from tr()). Behaves as the English str."""
    ja: str

    def __new__(cls, en: str, ja: str):
        s = super().__new__(cls, en)
        s.ja = ja
        return s


def tr(en: str, ja: str, /, **values) -> Text:
    """A dynamic text in both languages: tr("saved {name}", "{name} を保存", name=n)."""
    return Text(en.format(**values) if values else en, ja.format(**values) if values else ja)


def ja_of(text: str) -> str:
    """The Japanese of an English text: tr() pairs, the catalog, then the patterns; else the text itself."""
    if isinstance(text, Text):
        return str(text.ja)
    if not isinstance(text, str) or not text:
        return text
    if text in JA:
        return JA[text]
    for rx, repl in PATTERNS:
        m = rx.fullmatch(text)
        if m:
            return repl(m) if callable(repl) else m.expand(repl)
    return text


class Language:
    """The current language of one viser server and every GUI element made through it."""

    def __init__(self, server, lang: str = "en"):
        self.server = server
        self.lang = lang if lang in LANGS else "en"
        self._lock = threading.RLock()
        self._handles: List[weakref.ref] = []           # every translated handle (weak: removed ones drop out)
        self._tab_groups: List[weakref.ref] = []
        self._listeners: List[Callable[[str], None]] = []
        self._wrap(server.gui)

    # ── showing text ──
    def show(self, text):
        """`text` in the current language, as a plain str: viser cannot send str subclasses such as Text."""
        out = ja_of(text) if self.lang == "ja" else text
        return str(out) if isinstance(out, str) else out

    def t(self, en: str, ja: str, /, **values) -> str:
        """The text in the current language (for text that is not a GUI property, e.g. 3D labels)."""
        return tr(en, ja, **values).ja if self.lang == "ja" else (en.format(**values) if values else en)

    def on_change(self, fn: Callable[[str], None]) -> None:
        """fn(lang) after every switch: for text the panel draws itself (tables, generated markdown)."""
        self._listeners.append(fn)

    def set(self, lang: str) -> None:
        if lang not in LANGS or lang == self.lang:
            return
        with self._lock:
            self.lang = lang
            for ref in list(self._handles):
                h = ref()
                if h is None:
                    self._handles.remove(ref)
                    continue
                try:
                    self._refresh(h)
                except Exception:                            # removed handle: forget it
                    self._handles.remove(ref)
            for ref in list(self._tab_groups):
                g = ref()
                if g is None or not getattr(g, "_i18n_tabs", None):
                    continue
                try:
                    g._tab_labels = tuple(self.show(x) for x in g._i18n_tabs)
                except Exception:
                    self._tab_groups.remove(ref)
        for fn in list(self._listeners):
            fn(lang)

    # ── wrapping viser ──
    def _wrap(self, gui) -> None:
        for name in dir(gui):
            if not name.startswith("add_") or name in ("add_tab_group",):
                continue
            orig = getattr(gui, name)
            if callable(orig):
                setattr(gui, name, self._wrapped_add(name, orig))
        orig_tab_group = gui.add_tab_group

        def add_tab_group(*a, **kw):
            g = orig_tab_group(*a, **kw)
            self._wrap_tab_group(g)
            return g
        gui.add_tab_group = add_tab_group

    def _wrapped_add(self, kind: str, orig):
        lang = self

        def add(*args, **kw):
            options = None
            if kind in _OPTION_KINDS:
                options = list(args[1] if len(args) > 1 else kw.get("options", ()))
                fwd = {o: lang.show(o) for o in options}
                if len(args) > 1:
                    args = (args[0], tuple(fwd[o] for o in options)) + tuple(args[2:])
                else:
                    kw["options"] = tuple(fwd[o] for o in options)
                if "initial_value" in kw and kw["initial_value"] in fwd:
                    kw["initial_value"] = fwd[kw["initial_value"]]
            texts = {}
            if args and isinstance(args[0], str):
                key = "content" if kind == "add_markdown" else ("title" if kind == "add_modal" else "label")
                texts[key] = args[0]
                args = (lang.show(args[0]),) + tuple(args[1:])
            for k in ("hint", "label", "content", "title"):
                if isinstance(kw.get(k), str):
                    texts[k] = kw[k]
                    kw[k] = lang.show(kw[k])
            h = orig(*args, **kw)
            try:
                lang._adopt(h, texts, options)
            except Exception:                                # a handle viser does not let us extend: as is
                pass
            return h
        return add

    def _wrap_tab_group(self, g) -> None:
        lang = self
        g._i18n_tabs = []
        orig = g.add_tab

        def add_tab(label: str, *a, **kw):
            g._i18n_tabs.append(label)
            return orig(lang.show(label), *a, **kw)
        g.add_tab = add_tab
        self._tab_groups.append(weakref.ref(g))

    def _adopt(self, h, texts: Dict[str, str], options: Optional[List[str]]) -> None:
        """Give handle `h` a per-handle subclass: English in the code, the current language on screen."""
        lang = self
        base = type(h)
        state = {"texts": dict(texts), "options": list(options) if options is not None else None}
        base_setattr = base.__setattr__
        base_getattr = getattr(base, "__getattr__", None)
        value_prop = getattr(base, "value", None)
        options_prop = getattr(base, "options", None)

        def fwd(v):
            return lang.show(v) if state["options"] is not None and v in state["options"] else v

        def rev(v):
            if state["options"] is None:
                return v
            for o in state["options"]:
                if v == o or v == lang.show(o) or v == ja_of(o):
                    return o
            return v

        def __setattr__(obj, name, v):
            if name in _TEXT_PROPS and isinstance(v, str):
                state["texts"][name] = v
                v = lang.show(v)
            elif name == "options" and state["options"] is not None:
                state["options"] = list(v)
                v = tuple(lang.show(o) for o in v)
            elif name == "value" and state["options"] is not None:
                v = fwd(v)
            base_setattr(obj, name, v)

        ns = {"__setattr__": __setattr__, "_i18n_state": state}
        if base_getattr is not None:
            def __getattr__(obj, name):
                if name in _TEXT_PROPS and name in state["texts"]:
                    return state["texts"][name]
                v = base_getattr(obj, name)
                if name == "options" and state["options"] is not None:
                    return tuple(state["options"])
                return v
            ns["__getattr__"] = __getattr__
        if state["options"] is not None and isinstance(value_prop, property):
            ns["value"] = property(lambda obj: rev(value_prop.fget(obj)), lambda obj, v: value_prop.fset(obj, v))
        if state["options"] is not None and isinstance(options_prop, property):
            ns["options"] = property(lambda obj: tuple(state["options"]),
                                     lambda obj, v: options_prop.fset(obj, v))
        if isinstance(getattr(base, "content", None), property) and "content" in texts:
            cprop = base.content
            ns["content"] = property(lambda obj: state["texts"].get("content", cprop.fget(obj)),
                                     lambda obj, v: cprop.fset(obj, v))
        h.__class__ = type(base.__name__, (base,), ns)
        self._handles.append(weakref.ref(h))

    def _refresh(self, h) -> None:
        """Show handle h in the current language (texts, options, keeping its English value)."""
        state = h._i18n_state
        base = type(h).__mro__[1]
        for name, en in state["texts"].items():
            base.__setattr__(h, name, self.show(en))
        if state["options"] is not None:
            shown = tuple(self.show(o) for o in state["options"])
            if isinstance(getattr(base, "options", None), property):     # dropdown: options + its value
                value = h.value                                   # English, via the subclass
                _push(h, options=shown, value=self.show(value) if value in state["options"] else shown[0])
            else:                                                 # button group: a click is not a value
                _push(h, options=shown)


def _push(h, **changes) -> None:
    """Show new props / value on the clients WITHOUT running the handle's callbacks (a language switch is not
    a user's choice). viser's own setters would: a value assignment calls on_update / on_click, and a dropdown
    whose value is not in its new options resets it (and calls them)."""
    from viser._messages import GuiUpdateMessage
    impl = h._impl
    for k, v in changes.items():
        if k == "value":
            impl.value = v
        else:
            setattr(impl.props, k, v)
    impl.gui_api._websock_interface.queue_message(GuiUpdateMessage(impl.uuid, changes))
