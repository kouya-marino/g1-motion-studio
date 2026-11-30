# slide_grasp — slide-grasp simulator

Brought over as is from humanoid-g1 (`.local-docs/g1sim` and `.local-docs/sim`, not in that repo's git) as the
starting point of the editor's Slide grasp tab. Nothing here touches the robot.

- `app.py`: browser GUI (viser, http://localhost:8088, apart from `studio/editor.py` on 8080).
  Replays a G1 grasp record (`pg_*.json`), recomputes the slide grasp with the G1's own `upper_body/arm_actions.py`
  (no reimplementation), shows the arm/hand, waypoints, table clearance and a timing chart (plan vs record).
- `simcore.py`: the calculation core (also a CLI). `sim/slide_sim.py`, `sim/g1_kin.py`: numpy IK/FK matching
  the G1's pinocchio IK within ~0.3 cm; `sim/stubs/` replaces pinocchio / pink / serial so the G1's code imports on a PC.
- `bag_sweep.py`, `relax.py`, `free_hover.py`, `fixed_raise.py`: studies of where the slide grasp's IK fails.
- `models/`: Unitree's public `g1_description` URDFs + meshes (BSD-3-Clause) with the Inspire DFQ hand grafted on
  (`build_model.py`), plus a light mesh set for display.

**Needs** a humanoid-g1 checkout: `G1SIM_HUMANOID_REPO=<path>` (default `../humanoid-g1` next to this repo).
The code version can also be a `humanoid-g1-slide-relax` worktree next to it (branch feature/potato-slide-ik-relax).
Python 3.8 + numpy, viser 1.1.1, yourdfpy, trimesh, matplotlib. Run from this repo's root: `python studio/slide_grasp/app.py` (being folded into the editor as the **Slide grasp** tab).
The notes below are the original Japanese README.

---

# G1 シミュレーター（slide 把持）使い方

ロボットは動きません。G1 にも接続しません。PC のファイルだけを使います。

## 起動
このリポジトリの一番上のフォルダで：
```
python .local-docs/g1sim/app.py
```
「ブラウザで http://localhost:8088 を開いてください」と出たら、ブラウザで開く。最初の表示は数秒（表示用にロボットの形を軽くしてある：`models/meshes_light/`）。
止めるときは、PowerShell の窓で Ctrl+C。

## 画面の使い方
- **文字の大きさ**：一番上の「文字の大きさ」で 標準／大／特大 を選ぶ（初期は大）。
- **見る向き**：「斜め後ろ・正面・右横・左横・真上・手元」のボタン。手元は、再生中のその時刻の手を近くから見る。
  マウスでも動かせる：左ボタンのドラッグで回す、ホイールで近づく、右ボタンのドラッグで中心をずらす。

1. **記録から読む**：G1 の記録（`.local-docs/g1_records/` と `Documents/G1_logs/g1/records/`）を選び、「記録の袋・テーブル・引数を入れる」。
2. **場面：記録から読んだ値**：テーブルと袋。名前の後ろの印で、値の出どころが分かる。
   ［記録］G1 の記録の値、［変更］記録の値から変えた（試し）、［仮］記録に無かったので仮の値。欄にマウスを乗せると、記録のどこから読んだかと記録の値が出る。
3. **場面：推定・手で入れる値**：天板の厚さ［推定］、ロボットの立ち位置［手入力］。G1 では測っていない値。
   （数字を変えると 3D がすぐ変わる。計算し直すには「計算する」）
4. **動作**：腕、raise_deg、始める姿勢（休みの姿勢／記録の始めの手の位置）、コードの版（PC の今のコード／記録の commit）を選び、「計算する」。
   「指の角度と力（試し）」で、開く・親指・閉じるの指の角度（6 本、0〜1000）と力を変えられる。「動作の時間の倍率（試し）」で腕の動作の時間を縮められる。どちらも G1 は変わらない。
   「止まらない動きの試し」で、中継点での待ち・減速・段階の始めの 0.5 s を無くした場合の合計時間と関節の速さを、G1 と同じ動き方と比べられる。
   「青い球を動かす（試し）」を ON にすると、青い球に矢印が出る。つまんで動かして離すと、その点で計算し直す（灰色の小さい球 = 動かす前の G1 の点）。
5. **再生**：時刻のつまみ、または「再生 / 停止」。テーブルに一番近い部品の点が色で出る。
6. **結果**：通る／断られる（G1 と同じ理由の文）、段階ごとの時間とテーブルとの距離。
7. **タイミングチャート**：予定（計算）と G1 の記録（実測）を並べる。下はテーブルとの距離。「大きく表示」（「5. 再生」にもある）で画面いっぱいに開く。
8. **要約の書き出し**：「要約を書き出す」で `out/brief_<日時>.md`（と .json、チャートの .png）ができる。

## 画面なしで（コマンドで使う）
```
python .local-docs/g1sim/simcore.py --record .local-docs/g1_records/pg_20261030_201759_274.json --json
python .local-docs/g1sim/simcore.py --x 0.40 --y -0.10 --arm right
python .local-docs/g1sim/simcore.py --commit record --start record
```

## 中身
| ファイル | 役割 |
|---|---|
| `app.py` | 画面（viser） |
| `simcore.py` | 計算。G1 の `arm_actions.py` の関数（`potato_slide_plan`・`potato_slide_solve`・`PotatoSlideMove`・`register_actions`）をそのまま呼び、`arm_control_3` と同じ式で 50 Hz の動きにする。各段階は前の段階の終わりの角度から始める |
| `build_model.py` | 表示用のモデル `models/g1_inspire.urdf` を作る（体は G1 と同じ URDF、手は公開の Inspire ハンド） |
| `models/` | Unitree の公開データ（https://github.com/unitreerobotics/unitree_ros 、BSD-3-Clause） |
| `../sim/` | 前の試作（numpy の IK `g1_kin.py`、偽のロボット `slide_sim.py` など）。`simcore.py` が使う |

## 注意
- 「通る」は安全の保証ではない。実機の手は 1.5〜4 cm 沈む（PC には入っていない）。
- テーブルとの距離は公開モデルの部品の形で測る。手の形・指の曲がり方は近似（G1 の手と同じかは未確認）。
- 手の開閉の時間は推定（1 回 1.9 s、G1 の記録から）。
