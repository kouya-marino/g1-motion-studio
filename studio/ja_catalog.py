"""Japanese for the editor's panel, keyed by the exact English text the code shows (studio/i18n.py).

Add a line here when a label, hint, option or fixed message is added or changed in English; a text missing
here simply stays English in JP mode. Dynamic messages use i18n.tr(en, ja) at the place they are built, or a
pattern below.
"""
import re

JA = {
    # ── always visible ──
    "**Status:** ready": "**状態：** 準備完了",
    "STOP robot": "ロボット停止",
    "Releases the arms smoothly over 3 s": "腕を 3 秒かけてゆっくり放します",
    "Reset": "リセット",
    "New sequence": "新しいシーケンス",
    "Arm to home": "腕をホームへ",
    "View": "視点",
    "Show center of mass": "重心を表示",
    "Grey = standing normally (default arms); red = simulated (editor pose or the planned pose during a run); "
    "blue = the real robot (live view or run)":
        "灰色＝ふつうに立った姿勢（腕は既定）、赤＝シミュレーション（編集中の姿勢、または実行中の計画の姿勢）、"
        "青＝実機（ライブ表示または実行中）",
    "Show step labels": "ステップのラベルを表示",
    "The name, time and position next to each step's point in 3D (the points and hand paths stay)":
        "3D で各ステップの点の横に出る名前・時刻・位置（点と手の軌跡は残ります）",
    "_no table: not drawn, not checked_": "_テーブルなし：表示もチェックもしません_",
    "planning ...": "計画中 ...",
    "Language": "言語",

    # ── tabs ──
    "Build": "作成",
    "Sequence": "シーケンス",
    "Whole body": "全身",
    "Robot": "ロボット",
    "Slide grasp": "スライド把持",

    # ── Build ──
    "Choose the **target**, drag it (green) to the object, then plan the pick.":
        "**目標物**を選び、（緑の）目標を物の位置へドラッグしてから、つかむ動作を計画します。",
    "Target": "目標物",
    "The hand grasps its centre. Not checked for collision": "手はその中心をつかみます。衝突はチェックしません",
    "Target centre xyz (m)": "目標の中心 xyz (m)",
    "Pelvis frame; the centre is the grasp point": "骨盤座標。中心がつかむ点です",
    "Target yaw (deg)": "目標のヨー (度)",
    "Turn about the vertical; 0 = facing the G1": "鉛直軸まわりの回転。0 ＝ G1 の方を向く",
    "Place on table": "テーブルに置く",
    "Stand the target on the table top (x, y kept)": "目標をテーブルの上に立てます（x, y はそのまま）",
    "Approach distance (m)": "近づく距離 (m)",
    "Lift height (m)": "持ち上げる高さ (m)",
    "Lift after grasp": "つかんだ後に持ち上げる",
    "Off: the pick ends holding at the grasp": "オフ：つかんだ位置で保持して終わります",
    "After the grasp": "つかんだ後",
    "put it back": "元に戻す",
    "hold": "持ったまま",
    "put it back: put down, open, back out the way in (safe return, both hands); hold: keep holding (the return may be refused)":
        "元に戻す：置いて手を開き、来た道を戻ります（両手とも安全に戻れます）。持ったまま：持ち続けます（戻りが拒否されることがあります）",
    "Sag compensation (cm)": "たわみ補正 (cm)",
    "Plan pick aims this much higher: the arms hang 5-6 cm below the command at a reach (chips default 5, else 0)":
        "Plan pick をこの分だけ高く狙います：腕を伸ばすと指令より 5〜6 cm 下がります（ポテトチップスの既定は 5、ほかは 0）",
    "Pick with": "使う腕",
    "auto": "自動",
    "right": "右",
    "left": "左",
    "both": "両方",
    "auto: the arm on the target's side first": "自動：目標がある側の腕を先に使います",
    "Replace sequence": "シーケンスを置き換える",
    "Off: add the pick at the end of the arm's lane": "オフ：つかむ動作をその腕のレーンの最後に追加します",
    "Plan pick at target": "目標をつかむ動作を計画",
    "With the table on, the hand is first raised above the table top": "テーブルがオンのとき、手はまずテーブル面より上に上げます",
    "Cancel planning": "計画を中止",
    "Stops a Plan pick that is still searching (it can take a minute)": "探索中の計画を止めます（1 分ほどかかることがあります）",
    "Target size": "目標物の大きさ",
    "Width / diameter (cm)": "幅／直径 (cm)",
    "Height (cm)": "高さ (cm)",
    "Depth (cm)": "奥行き (cm)",
    "Chips bag only: front-back size (the bag lies flat)": "チップスの袋のみ：前後の大きさ（袋は寝かせて置く）",
    "Table": "テーブル",
    "Show table": "テーブルを表示",
    "Off: no table drawn and no table check": "オフ：テーブルを表示せず、チェックもしません",
    "Floor to the TOP surface": "床から天板の上面まで",
    "Near edge from waist (cm)": "腰から手前の縁まで (cm)",
    "Pelvis origin to the table's near edge, forward (x)": "骨盤の原点からテーブルの手前の縁まで、前方 (x)",
    "Shift left (+) / right (-) (cm)": "左 (+)／右 (-) へずらす (cm)",
    "Move the hand": "手を動かす",
    "Arm": "腕",
    "Hand xyz (m)": "手の位置 xyz (m)",
    "Move hand to xyz": "手を xyz へ動かす",
    "Take robot's arm pose": "実機の腕の姿勢を取り込む",
    "Read the G1's real arms (read-only); then Add move": "G1 の実際の腕を読みます（読むだけ）。そのあと「動作を追加」",
    "Add move": "動作を追加",
    "Left at 'move': numbered move1, move2, ...": "「move」のままなら move1, move2, ... と番号を付けます",
    "A block at the end of the arm's lane; both: one block per lane, starting together. The other arm holds.":
        "その腕のレーンの最後にブロックを追加。両方：レーンごとに 1 つ、同時に開始。もう一方の腕はそのまま。",
    "Motion": "動き方",
    "joint (fast)": "関節（速い）",
    "line (precise)": "直線（正確）",
    "Advanced": "詳細",
    "Manual pick: approach": "手動でつかむ：近づき",
    "Manual pick (arm + gizmo orientation)": "手動でつかむ（腕＋ギズモの向き）",
    "Use editor pose as home": "編集中の姿勢をホームにする",

    # ── Sequence ──
    "Lane sliders": "レーンのスライダー",
    "Play preview": "プレビュー再生",
    "Undo": "元に戻す",
    "Redo": "やり直す",
    "_no blocks_": "_ブロックなし_",
    "Selected block": "選択中のブロック",
    "Start (s)": "開始 (s)",
    "Duration (s)": "時間 (s)",
    "Set": "設定",
    "Apply Start and Duration (0.1 s grid)": "開始と時間を反映（0.1 秒刻み）",
    "Hand at end": "終わりの手",
    "open": "開く",
    "closed": "閉じる",
    "Drag its point in 3D": "3D でその点をドラッグ",
    "Read the G1's real arm (read-only): this block then ends there (as a joint move)":
        "G1 の実際の腕を読みます（読むだけ）。このブロックはそこで終わります（関節の動きとして）",
    "Home (start pose)": "ホーム（開始の姿勢）",
    "Home: **standing pose** (default)": "ホーム：**立った姿勢**（既定）",
    "Use robot pose": "実機の姿勢を使う",
    "Reset to standing": "立った姿勢に戻す",
    "File": "ファイル",
    "Save as": "名前",
    "Save": "保存",
    "Asks before overwriting an existing file": "既にあるファイルを上書きする前に確認します",
    "Saved sequences": "保存したシーケンス",
    "Load selected": "選択したものを読み込む",
    "Delete selected": "選択したものを削除",
    "Asks first; removes the file": "先に確認してから、ファイルを削除します",
    "Asks first": "先に確認します",
    "Refresh list": "一覧を更新",
    "Export for grasp": "把持用に書き出す",
    "Object": "物",
    "bottle": "ボトル",
    "chips": "チップス",
    "Side": "側",
    "Where the object is, seen from the G1: right = right arm + hand": "物がある側（G1 から見て）：右＝右の腕と手",
    "Role": "役割",
    "approach": "近づき",
    "carry": "運搬",
    "serve": "差し出し",
    "home": "ホーム",
    "approach: from idle, ends open in front of the object; carry / serve: a pose (last frame); home: back to idle, no object":
        "近づき：休みの姿勢から始め、物の手前で開いて終わる。運搬／差し出し：姿勢（最後のフレーム）。"
        "ホーム：休みの姿勢に戻る、物なし",
    "Overwrite": "上書き",
    "Replace an existing export of this name": "同じ名前の書き出しを置き換えます",
    "Checks the current sequence, then writes it for the arm server": "今のシーケンスをチェックしてから、アームサーバー用に書き出します",

    # ── Robot ──
    "Stop **g1-armserver** first. Dry run, then Play; **STOP** (top) releases the arms.":
        "先に **g1-armserver** を止めてください。ドライラン、それから再生。**ロボット停止**（上）で腕を放します。",
    "Speed": "速さ",
    "Return to start": "最初の姿勢に戻る",
    "Hold at end (max 60 s)": "最後で保持（最大 60 秒）",
    "Keep the arms at the last pose until STOP robot (or the time limit); replaces Return to start":
        "ロボット停止（または時間切れ）まで最後の姿勢で腕を保持します。「最初の姿勢に戻る」の代わり",
    "Dry run": "ドライラン",
    "Play on robot": "実機で再生",
    "Live robot view": "実機のライブ表示",
    "3D model follows the real robot (read-only)": "3D モデルが実機に合わせて動きます（読むだけ）",
    "Show temperatures": "温度を表示",
    "_idle_": "_待機中_",
    "Live joints": "関節（ライブ）",
    "Settings": "設定",
    "DDS interface": "DDS インターフェース",
    "remote: the agent's --iface on the G1 is used": "リモート：G1 のエージェントの --iface を使います",
    "Use hands": "手を使う",
    "Pelvis above floor (cm)": "床からの骨盤の高さ (cm)",
    "The floor grid, the centre-of-mass view and the table (its height is from the floor). 70.8 = the G1's "
    "odometry, standing in walk mode; check once with a tape":
        "床のグリッド、重心の表示、テーブル（高さは床から）に使います。70.8 ＝ 歩行モードで立った G1 の"
        "オドメトリ。一度メジャーで確認してください",
    "Info": "情報",
    "Play on the real robot?": "実機で再生しますか？",
    "Type PLAY": "PLAY と入力",
    "Start": "開始",
    "Cancel": "キャンセル",
    "Delete": "削除",
    "New sequence?": "新しいシーケンスにしますか？",

    # ── Whole body ──
    "**Simulation only.** Whole-body poses (legs, waist, arms) checked on every frame; nothing here is ever played on the G1.":
        "**シミュレーションのみ。** 全身の姿勢（脚・腰・腕）を毎フレームチェックします。ここのものは G1 では一切再生しません。",
    "Show whole body in 3D": "全身を 3D で表示",
    "The model shows this tab's pose, soles on the floor grid; off = the arm editor again. Any edit here ticks it":
        "モデルがこのタブの姿勢を表示します（足裏は床のグリッド上）。オフ＝腕の編集に戻ります。ここで編集すると自動でオン",
    "Pose": "姿勢",
    "Preset": "プリセット",
    "Body down (cm)": "体を下げる (cm)",
    "Pelvis lowered from standing; the legs are solved with the soles flat": "立った姿勢から骨盤を下げます。脚は足裏を平らにして解きます",
    "Keep feet flat": "足裏を平らに保つ",
    "A leg slider re-solves that leg's other joints and the other leg: soles flat, feet on their spots, pelvis tilt kept":
        "脚のスライダーを動かすと、その脚のほかの関節ともう一方の脚を解き直します：足裏は平ら、足は同じ場所、骨盤の傾きはそのまま",
    "Waist": "腰",
    "Arms from": "腕の取り込み元",
    "Set arms": "腕を設定",
    "Both arms (and their hand values) from the choice above": "上で選んだものから両腕（と手の値）を取り込みます",
    "Arms": "腕",
    "Floor frame: **x** forward, **y** left, **z** up from the floor. Drag the gizmo on a hand in 3D (whole-body view) to move it; legs and waist stay.":
        "床座標：**x** 前、**y** 左、**z** 床から上。3D（全身表示）で手のギズモをドラッグして動かします。脚と腰はそのまま。",
    "Move hand": "手を動かす",
    "Step (cm)": "刻み (cm)",
    "Move": "動かす",
    "Points": "点",
    "Hand points in the floor frame (x forward, y left, z up from the floor). Drag the marker (whole-body view) or type x, y, z, then Add point.":
        "床座標での手の点（x 前、y 左、z 床から上）。マーカーをドラッグ（全身表示）するか x, y, z を入力して、「点を追加」。",
    "Hand": "手",
    "The hand that Go to point / Points → keyframes moves": "「点へ移動」と「点 → キーフレーム」で動かす手",
    "Marker xyz (m)": "マーカー xyz (m)",
    "Floor frame; follows the 3D marker, typing moves it": "床座標。3D のマーカーに合わせて変わり、入力するとマーカーが動きます",
    "New point name": "新しい点の名前",
    "Empty: point1, point2, ...": "空なら point1, point2, ...",
    "Add point": "点を追加",
    "A point at the marker, at the end of the list": "マーカーの位置に点を一覧の最後に追加します",
    "Marker to hand": "マーカーを手へ",
    "The marker onto the chosen hand": "選んだ手の位置にマーカーを置きます",
    "Selected point": "選択中の点",
    "Selecting a point puts the marker on it": "点を選ぶとマーカーがそこへ移ります",
    "Rename to": "新しい名前",
    "Rename": "名前を変更",
    "Point": "点",
    "Up": "上へ",
    "Down": "下へ",
    "Go to point": "点へ移動",
    "The chosen hand to the selected point (IK in the current pose, hand orientation kept); then Add keyframe":
        "選んだ手を選択中の点へ動かします（今の姿勢から IK、手の向きはそのまま）。そのあと「キーフレームを追加」",
    "Duration per point (s)": "1 点あたりの時間 (s)",
    "Points → keyframes": "点 → キーフレーム",
    "One keyframe per point, in order, at the end of the list: this pose with the hand at the point":
        "点ごとに 1 つのキーフレームを順に一覧の最後へ追加：この姿勢で手をその点に置いたもの",
    "Keyframes": "キーフレーム",
    "Selected": "選択中",
    "Selecting a keyframe puts its pose into the controls above": "キーフレームを選ぶと、その姿勢が上の設定に入ります",
    "Name": "名前",
    "Empty: pose1, pose2, ...": "空なら pose1, pose2, ...",
    "Time to move into this pose from the previous keyframe (the first: from standing)":
        "前のキーフレームからこの姿勢までの時間（最初は立った姿勢から）",
    "Add keyframe": "キーフレームを追加",
    "This pose at the end of the list (refused if a frame fails)": "この姿勢を一覧の最後に追加します（チェックに通らないフレームがあれば追加しません）",
    "Update selected": "選択中を更新",
    "The selected keyframe takes this pose, name and duration": "選択中のキーフレームをこの姿勢・名前・時間にします",
    "Edit": "編集",
    "Clear": "すべて消す",
    "Preview": "プレビュー",
    "Plays the list in 3D from standing": "立った姿勢から一覧を 3D で再生します",
    "Stop preview": "プレビューを止める",
    "Show worst frame": "一番危ないフレームを表示",
    "The frame with the smallest CoM margin (display only)": "重心の余裕が一番小さいフレーム（表示のみ）",
    "wholebody/<name>.json; asks before overwriting": "wholebody/<名前>.json。上書きする前に確認します",
    "Saved": "保存済み",
    "Left arm": "左腕",
    "Right arm": "右腕",
    "Left leg": "左脚",
    "Right leg": "右脚",
    "Last 20 timeline edits": "タイムラインの最近 20 件の編集",

    # ── Slide grasp ──
    "**Simulation only.** humanoid-g1's slide grasp (the arm server's own code, run on this PC). Nothing here moves the robot.":
        "**シミュレーションのみ。** humanoid-g1 の slide 把持（アームサーバーと同じコードを PC で動かす）。ここではロボットは動きません。",
    "Show slide grasp in 3D": "slide 把持を 3D で表示",
    "The 3D view shows the simulator's robot, table, bag and waypoints; off = the arm editor again":
        "3D にシミュレーターのロボット・テーブル・袋・中継点を出します。オフ＝腕の編集に戻ります",
    "Camera": "見る向き",
    "Moves only your view (drag: rotate, right-drag: move, wheel: zoom)": "自分の画面だけ動きます（左ドラッグ：回す、右ドラッグ：ずらす、ホイール：近づく）",
    "Back diagonal": "斜め後ろ", "Front": "正面", "Right side": "右横", "Left side": "左横", "Top": "真上", "Hand close-up": "手元",
    "1. Record": "1. 記録から読む",
    "Robot record": "G1 の記録",
    "(no records yet)": "（記録が見つからない）",
    "Load record (bag, table, arguments)": "記録の袋・テーブル・引数を入れる",
    "Fetch new records from the robot": "G1 から新しい記録を取ってくる",
    "Runs humanoid-g1's tools/pull_potato_logs.py --once (reads only, from the arm server); then refreshes the list":
        "humanoid-g1 の tools/pull_potato_logs.py --once を回して一覧を作り直す（アームサーバーから読むだけ）",
    "2. Scene from the record (m, deg)": "2. 場面：記録から読んだ値（m・度）",
    "[record] the robot's value (camera, object detection) · [changed] changed from it (a test) · [assumed] not in the record. Hover a field for where it comes from.":
        "［記録］G1 の記録の値（カメラ・物体検出で測った値）・［変更］記録の値から変えた（試し）・［仮］記録に無かったので仮に入れた値。"
        "欄にマウスを乗せると、記録のどこから読んだかが出る。",
    "Values": "値",
    "Values ": "値",
    "3. Scene: estimated and typed values": "3. 場面：推定・手で入れる値",
    "Values the robot does not measure": "記録には無い値（G1 では測っていない）",
    "4. Motion": "4. 動作",
    "**raise_deg**: how far the hand is tilted fingertips-up while sliding (0 = the default palm). **Calculate**: the robot's own functions plan the waypoints, check reach and table distance (refusing for the robot's reasons), build the arm motion and measure the distance to the table. The robot does not move.":
        "**raise_deg**：すべらせる間の手を、指先が上がる向きに何度起こすか（0 = 基準の手のひらの向き）。"
        "**計算する**：G1 と同じ関数で、中継点を決め → 届くか・テーブルに近すぎないかを確かめ（だめなら G1 と同じ理由で断る）→ "
        "腕に送る動きを作り → テーブルとの距離を測る。ロボットは動かない。",
    "raise_deg (wrist raise angle)": "raise_deg（手首を上げる角度）",
    "How far the hand is tilted fingertips-up while sliding (0 = default)": "すべらせる間の手を、指先が上がる向きに何度起こすか（0 = 基準の向き）",
    "Start pose": "始める姿勢",
    "rest pose": "休みの姿勢",
    "hand position at the record's start": "記録の始めの手の位置",
    "Code version": "コードの版",
    "current code (humanoid-g1 checkout)": "今のコード（humanoid-g1 のチェックアウト）",
    "the record's commit": "記録の commit",
    "working-folder code (slide-relax)": "作業フォルダのコード（slide-relax）",
    "Motion time scale (test)": "動作の時間の倍率（試し）",
    "1.0x (as on the robot)": "1.0 倍（G1 と同じ）",
    "0.9x": "0.9 倍", "0.8x": "0.8 倍", "0.7x": "0.7 倍", "0.6x": "0.6 倍", "0.5x": "0.5 倍",
    "Shortens the arm motions together; simulator only, the robot is unchanged. Hand open / close times stay":
        "腕の動作列の時間をまとめて縮める。シミュレーターだけの試しで、G1 は変わらない。手の開閉の時間は変えない",
    "Move the blue spheres (test)": "青い球を動かす（試し）",
    "On: arrows on the blue spheres. Drag one and release: recalculated at that point (the robot's IK and checks; unreachable or too-close points are refused). Small grey spheres = the robot's points before moving.":
        "ON にすると青い球に矢印が出る。矢印をつまんで動かし、離すと、その点で計算し直す（G1 と同じ IK・確認。"
        "届かない・テーブルに近すぎる点は断られる）。灰色の小さい球 = 動かす前の G1 の点。",
    "Drag the blue spheres": "青い球をつまんで動かす",
    "Recalculate on release": "離したらすぐ計算し直す",
    "Back to the robot's points": "G1 の点に戻す",
    "Also show the motion after a missed grasp": "つかみ損ねたときの動きも見る",
    "Open the fingers → move aside → grasp the same bag again → missed again → open → rest pose (as POTATO_SL_RETRIES 1; working-folder code only)":
        "指を開く → 手を side（テーブルの端の外）へよける → 同じ袋をもう一度つかむ → 2 回目も損ねたとして指を開く → 休みの位置へ"
        "（G1 の POTATO_SL_RETRIES 1 と同じ流れ。コードの版が作業フォルダのときだけ）",
    "Non-stop motion (test)": "止まらない動きの試し",
    "Change how the arm stops at waypoints (simulator only). \"No wait\" alone keeps the total time (it moves slower); combine with \"pass through\", \"no 0.5 s start\" or the time scale to shorten it.":
        "中継点で止まる動きを変えて試す（シミュレーターだけ。G1 は変わらない）。「待ちを無くす」だけでは合計時間は変わらない"
        "（同じ時間でゆっくり動く）。時間を縮めるには「通り抜ける」「始めの 0.5 s を無くす」や「時間の倍率」と組み合わせる",
    "Options": "選択",
    "Finger angles and forces (test)": "指の角度と力（試し）",
    "Six angles, comma-separated: little, ring, middle, index, thumb bend, thumb rotation (0–1000, 1000 = open). Force = the finger force limit (set_all_finger_forces); the PC does not simulate contact, so force only shows in the settings and the chart.":
        "角度 6 個をカンマで区切る：小指, 薬指, 中指, 人差し指, 親指の曲げ, 親指の回転（0〜1000、1000 = 開く）。"
        "力は指の力の上限（G1 の set_all_finger_forces）。PC では物との接触を計算しないので、力は設定とチャートの表示だけ",
    "Back to the robot's settings": "G1 の設定に戻す",
    "Calculate": "計算する",
    "The robot's calculation; result, motion and timing chart (the robot does not move)":
        "G1 と同じ計算をして、結果・動き・タイミングチャートを作る（ロボットは動かない）",
    "5. Playback and timing chart": "5. 再生とタイミングチャート",
    "**Red vertical line = now.** Move \"Time\": the line and the robot move together. Top: plan (dark blue = arm moves, light blue = waits, orange = hand). Middle: the robot's record. Bottom: closest distance to the table (cm).":
        "**赤い縦線 = 今の時刻。** 「時刻」のつまみを動かすと、赤い線とロボットが一緒に動く。上の段：計算（予定）"
        "（濃い青 = 腕が動く、薄い青 = 止まって待つ、橙 = 手の開閉）。中の段：G1 の記録（実測）。下の段：テーブルとの一番近い距離（cm）。",
    "Time s": "時刻 s",
    "Play / stop": "再生 / 停止",
    "Playback speed": "速さ",
    "0.5x ": "0.5 倍",
    "1x": "1 倍", "2x": "2 倍", "4x": "4 倍",
    "Show the timing chart full size": "タイミングチャートを画面いっぱいに表示",
    "6. Result": "6. 結果",
    "(press Calculate)": "（「計算する」を押す）",
    "7. Export summary": "7. 要約の書き出し",
    "Export summary (studio/slide_grasp/out/brief_*)": "要約を書き出す（studio/slide_grasp/out/brief_*）",
    "No wait at the end of a segment": "待ちを無くす",
    "Pass through waypoints": "中継点を通り抜ける",
    "No 0.5 s hold at each stage start": "始めの 0.5 s を無くす",

    # ── fixed status messages ──
    "preview is playing": "プレビュー再生中です",
    "select a block first": "先にブロックを選んでください",
    "reading the robot's arm pose ...": "実機の腕の姿勢を読んでいます ...",
    "file name: letters, digits, - and _ only": "ファイル名：英字・数字・- と _ だけ",
    "no saved sequence to delete": "削除する保存済みシーケンスがありません",
    "no blocks to preview": "プレビューするブロックがありません",
    "preview: hold": "プレビュー：保持",
    "live robot view: the model follows the G1 (read-only)": "実機のライブ表示：モデルが G1 に合わせて動きます（読むだけ）",
    "the player is running: wait for it (or STOP robot) before a new dry run":
        "プレーヤーが動いています：新しいドライランの前に終わるのを待つか、ロボット停止してください",
    "the player is running: wait for it (or STOP robot)": "プレーヤーが動いています：終わるのを待つか、ロボット停止してください",
    "run the dry run first (the sequence or options changed since)": "先にドライランをしてください（その後シーケンスか設定が変わりました）",
    "STOP sent: releasing the arms over 3 s": "停止を送りました：3 秒かけて腕を放します",
    "nothing is running": "何も動いていません",
    "whole-body preview is playing (Stop preview)": "全身のプレビュー再生中です（「プレビューを止める」）",
    "whole-body keyframes cleared (Undo brings them back)": "全身のキーフレームを消しました（「元に戻す」で戻ります）",
    "no keyframes to preview": "プレビューするキーフレームがありません",
    "no saved whole-body file to delete": "削除する全身のファイルがありません",
    "arms back to home": "腕をホームに戻しました",
    "the sequence is already empty": "シーケンスは既に空です",
    "ok": "OK",
    "that position is out of reach with this hand orientation": "その位置にはこの手の向きでは届きません",
    "moved": "動かしました",
    "not saved": "保存しませんでした",
    "not deleted": "削除しませんでした",
    "preview: back to home": "プレビュー：ホームに戻る",
    "the player is busy; live view starts with the next run": "プレーヤーが使用中です。ライブ表示は次の実行から始まります",
    "table off: not drawn, not checked": "テーブルオフ：表示もチェックもしません",
    "playing on the robot: STOP releases the arms": "実機で再生中：ロボット停止で腕を放します",
    "home = robot's current arm pose": "ホーム＝実機の今の腕の姿勢",
    "robot pose taken: press Add move (Arms: both, or one arm)": "実機の姿勢を取り込みました：「動作を追加」を押してください（腕：両方か片方）",
    "new sequence: no blocks": "新しいシーケンス：ブロックなし",
}

# Dynamic text the code builds without tr(): (pattern over the whole English text, Japanese replacement).
def _status(m):
    from studio.i18n import ja_of                       # late: i18n imports this module
    return "**状態：** " + ja_of(m.group(1))


PATTERNS = [
    (re.compile(r"\*\*Status:\*\* (.*)", re.S), _status),
]
