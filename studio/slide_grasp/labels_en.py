"""English for the slide-grasp simulator's Japanese texts (its stage names, record marks, chart labels).

Plain data, no imports: used by the editor's Slide grasp tab and by worker.py (English timing chart).
"""

STEP_EN = {"(1) 開く": "(1) open", "上げる→袋の手前の上": "raise → above, in front of the bag", "(2) 親指": "(2) thumb",
           "下ろす": "lower", "すべらせる": "slide", "(3) 閉じる": "(3) close", "持ち上げ→運搬姿勢": "lift → carry pose",
           "つかみ損ね：指を開く": "missed: open the fingers", "手を外側へよける": "move the hand aside",
           "2 回目も損ねた：指を開く": "missed again: open the fingers", "休みの位置へ": "to the rest pose"}
SECOND = "2 回目 "

# the robot record's marks, shown in Japanese by the simulator (app.LAP_JA values)
LAP_EN = {"テーブル計測": "table measured", "計算": "plan checked", "(1) 開く": "(1) open", "上げる→手前の上": "raise → above",
          "(2) 親指": "(2) thumb", "下ろす": "lowered", "すべらせる": "slid in", "(3) 閉じる": "(3) closed",
          "持ち上げ": "lifted", "カメラ確認": "camera check", "手のひら上へ": "palm-up done"}

CHART_EN = {"計算（予定）": "plan\n(calculated)", "G1 の記録（実測）": "robot record\n(measured)",   # 2 lines: the
            # margin is sized for the shorter Japanese
            "小指": "little", "薬指": "ring", "中指": "middle", "人差し指": "index", "親指 曲げ": "thumb bend",
            "親指 回転": "thumb rotation", "力の上限（設定）": "force limit (set)",
            "指の角度\n(1000=開く)": "finger angle\n(1000 = open)", "指の力\n（実測）": "finger force\n(measured)",
            "テーブルとの\n距離 cm": "distance to\ntable cm", "時刻 s": "time s"}

# camera presets of the simulator (its Japanese names) in the order shown, and their English
VIEW_EN = {"斜め後ろ": "Back diagonal", "正面": "Front", "右横": "Right side", "左横": "Left side", "真上": "Top",
           "手元": "Hand close-up"}


def step_en(label: str) -> str:
    if label.startswith(SECOND):
        return "2nd " + step_en(label[len(SECOND):])
    return STEP_EN.get(label, label)


def chart_en(text: str) -> str:
    """A text drawn on the timing chart, in English (numbers and unknown texts stay as they are)."""
    for table in (CHART_EN, LAP_EN):
        if text in table:
            return table[text]
    return step_en(text)
