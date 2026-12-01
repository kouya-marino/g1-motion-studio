"""Coloured status notifications over the 3D view: every status line the editor shows is also classified as
an error (red: refused, collision, out of reach, too fast, aborted), a warning (orange: late, hot, cancelled)
or OK (green: planned, dry run OK, run finished, added, loaded, saved). Progress lines ("planning: trying ...")
and plain notes show nothing. Red stays until the next message (or its close button); orange closes after
WARNING_S, green after OK_S. viser places notifications at the top left of the 3D view."""
import re
from typing import Optional

ERROR, WARNING, OK = "error", "warning", "ok"

_ERROR = re.compile(
    r"collision|refus|out of reach|too fast|cannot|can't|could not|failed|error|abort|not reachable|"
    r"no heartbeat|not connected|connection .*lost|e-stop|hits the table|not reached|not exported|not saved|"
    r"not moved|not deleted|not started|bad timeline edit|ended with code [1-9]|no arm/approach|"
    r"run the dry run first|would overlap|is running|missing", re.I)
_WARNING = re.compile(r"\blate\b|warning|°c|\bhot\b|cancel|preview is playing|not available|stall|"
                      r"within [0-9.]+ ?cm|nothing to|select a block first|no blocks|no keyframes", re.I)
_OK = re.compile(r"^(ok|moved|ready|planned|added|loaded|saved|exported|deleted|renamed|redone|undone|"
                 r"pick added|home =|robot pose taken|arms back to home|preview: back to home|"
                 r"robot run finished|dry run ok)|dry run ok|robot run finished", re.I)
_PROGRESS = re.compile(r"^(planning|reading|playing on the robot|dry run \.\.\.|holding the end pose)", re.I)

TITLES = {ERROR: "Refused / error", WARNING: "Warning", OK: "OK"}
TITLES_JA = {ERROR: "拒否 / エラー", WARNING: "注意", OK: "OK"}
COLORS = {ERROR: "red", WARNING: "orange", OK: "green"}
WARNING_S = 8.0
OK_S = 4.0


def status_level(msg: str) -> Optional[str]:
    """ERROR, WARNING, OK or None (progress lines and plain notes)."""
    text = (msg or "").strip()
    if not text or _PROGRESS.match(text):
        return None
    if _ERROR.search(text):
        return ERROR
    if _WARNING.search(text):
        return WARNING
    if _OK.search(text):
        return OK
    return None


class Banner:
    """One notification at a time on every connected browser: a new message replaces the previous one.
    Never raises (a closed browser tab must not break the editor)."""

    def __init__(self, server, enabled: bool = True):
        self.server = server
        self.enabled = enabled
        self._handles = []
        self.last: Optional[tuple] = None          # (level, msg) last shown, for tests

    def clear(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []

    def show(self, msg: str, text: Optional[str] = None, ja: bool = False) -> Optional[str]:
        """Show `text` (default msg) coloured by status_level(msg) (the English msg); `ja`: Japanese title.
        Returns the level (None: nothing shown)."""
        level = status_level(msg)
        if not self.enabled or level is None:
            return level
        self.clear()
        self.last = (level, msg)
        auto = None if level == ERROR else (WARNING_S if level == WARNING else OK_S)
        try:
            clients = list(self.server.get_clients().values())
        except Exception:
            clients = []
        for c in clients:
            try:
                self._handles.append(c.add_notification((TITLES_JA if ja else TITLES)[level], text or msg, with_close_button=True,
                                                        auto_close_seconds=auto, color=COLORS[level]))
            except Exception:
                pass
        return level
