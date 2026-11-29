# Ideas backlog (pruned 2026-11-27, score campaign)

Campaign objective: raise the *average score* of the shipped policy (deep3 = eval row 15, node TT).
Baseline now **157,095.2 over 400 games (20 seed blocks x 20), se 1,054.4** (#129). The 100-game
screen on the first 5 blocks reads 158,323.5 (se 2,105) — the same policy, 1.2k high from seed luck,
so always compare on the same blocks.

## What the noise floor allows
- 100 games -> se 2.1k (1.3%); 400 games -> se 1.05k (0.7%); paired per-block diffs -> se ~3.8k on
  100 games. **Adoption bar: >= 4%.** Everything measured this session sits inside +-2.6%.
- `phase_h4`'s per-block sd is 11,057 (deep3 is 4,707), so +3k from 4-ply would need 54 blocks
  (1,080 games, 5+ h) at t=2. The 400-game plan cannot settle it; treat h4 as a product trade
  (+2.0% point estimate for 2.24x ms/move, 1.75x leaves), not as a measurement to finish.
- 2-ply (row 2) is a 1-minute screen for a *net* only (shipped 142,740.2 on the 5-seed suite).
  A net that loses at 2-ply is dead; a win still has to be confirmed at row 15.
- The box runs at load-average 60-100 with memory pressure, so wall time swings 2-3x; the score is
  deterministic and load-immune. Long evals go in the background and get polled.
- Build once before a parallel suite: 5 concurrent `zig build` invocations serialize on the cache
  lock and are what pushes the load average to ~50 at the start of every wave.

## Open (all need a user decision or days of work)
- **CNN / residual MLP representation**: the only lever the author's own verdict (docs/
  solver-history.md:1595) leaves standing. Needs a new weight magic, a wasm build, an f32 converter
  and a full retrain. Expected +0-8%, unknown. `downmix` best was 90,792 (-14%) and `sym` collapsed,
  but neither was a learned conv.
- **Reward redefinition**: TD(0) on the game score is the fixed point of this recipe; the untested
  half of the author's verdict. Candidates: an explicit 4096/8192 arrival term, or a value trained on
  `score / moves` so the late game is not dominated by accumulation. No mechanism story yet.
- **Net ensemble at the leaf** (two independently trained nets averaged per leaf): different from
  SWA / weight averaging, which are refused, because the members are independent. Costs ~40% more
  per leaf and 1.9 h to train the second member; expected +1-3%, i.e. below the floor. Low priority.
- **`-Dfeat=6` at 300k serial** (2.7 h): closed by measurement at 20k (feat 6 is 3.5% *below*
  feat 0 serial), kept here only as the record of why the serial path was not paid for.
- **Rotation-canonical eval** (rotate so the max tile sits in a fixed corner): no format change,
  ~free, but the net is near-equivariant so expected ~0. Untested.
- **Product time budget**: endgame 4-ply is 10.03 ms/move native with 12/12 8192 (12 games, seed
  9200); the browser wasm build is ~3-5x slower. Shippable only if the app accepts that.

## Refused by measurement, do not retry without a changed assumption
- Schedule at the endgame: h3 (157,918.2, -2,907, 1 win/4 losses — the historical +4.6% was 40-game
  luck), h2/h1, cutoff 1e-3/0.02/0.05, recover-1-ply, deep4 whole-tree, spawn sampling K=2/3/4/6,
  stratified 1/2 cells, iterative deepening, rerank, risk weight.
- Capacity: warm growth 128/32 -> 160/40 via `scripts/widen-net.py --dup` + 30k polish = 154,157.9
  (-4,165.6) and the block sd collapsed 4,707 -> 2,178. Capacity from scratch (`h1=160`) diverged.
  **Note for any future widening: zero-padded units are permanently dead under plain ReLU
  (act'(0)=0, nn.zig:44-47/58); `--dup` copies columns and zeroes the readout instead.**
- Global features (`-Dfeat`): feat 0/1/6 serial 20k = 65,941.3 / 66,462.5 / 63,663.9 (60 games, row
  2), feat 6 par 35,311.7 vs feat 0 par 38,831.6. `par` merges a batch of 8 games into one step, so
  `par` at 20k games is 2,500 steps — the old "par is bad for feat" comparison was unpaired.
- Sharpening/distribution changes: `explore` 5% (21,224.4 at 100k, 12,614.2 at 400k), `open8`
  (30,916.6), `sym`/`symbatch`/`sym_leaf` (29,308.6), SWA, weight averaging, distillation
  (`d2`/`d3`/`dson`/`dist` best +1,184 +- 9,370), `tnet` (7,213-7,784 vs 66,186 control), `adam`
  (67,764 vs 77,798.8 SGD), `priority`/`midgame`/`midmix` buffers, `nstep`, `lam`/`rlam`, `mstd`,
  `oi`/`oi16`.
- Net recipe (13 rounds): games beyond 300k, stretched or fixed lr, seed 2/3 lotteries, longer
  constant-lr polish (90k = 578,303 < 584,697), anneal tail at 1e-4, seed-2 polish (won the 4-seed
  aggregate, lost both fresh seeds).

## Open: the endgame-depth dose (row 29 first measured 2026-11-27)
- **Row 29 `phase_h5` (5-ply at <=2 empties)**: 4 games seed 9000-9003, shipped net = 171,709.0
  (7,123 moves, 4/4 8192, 79,315 leaves/move, 13.57 ms/move) against row 8 h4's 163,104.0 on the
  same 4 games. Cost is 5.6x h4's leaves, so it is the most expensive shippable row tried so far.
  100-game screen running (`/tmp/h5_5blk.log`, blocks 9000-9080 to pair against #128's h4 numbers).
- **Cheaper doses to try if h5 wins**: h4w = 4-ply from 3 empties (the zone h4 does not cover);
  h5n = 5-ply only at <=1 empty (the last zone only, probably ~2x h4 rather than 5.6x).
- **Whether it is depth or the cut**: at <=2 empties the tree is tiny, so `{0,4,full_width}` (no
  1e-2 pruning) may buy the same accuracy as the extra ply at a fraction of the cost. `cut 1e-3` at
  3-ply bought nothing, but that was a different zone and a different polish.

## Open: corner discipline (issue #379, from the user's observation)
- Measure before coding: (a) the fraction of games whose max tile leaves the corner and the moves
  left after it does, (b) the shipped net's value delta for the same board with the max tile inside
  vs outside a corner (one `nn.forward` call per board, no search).
- Then a leaf term `-alpha * [max tile not in a corner]` as a new row (alpha 0.005/0.01/0.02), the
  shape of the refused `risk_weight` row 13, so the mechanism is "penalise the board the search
  returns to", not "add an input feature" (features are closed by #129).
- Risk: the corner is not free -- holding it costs mobility, so watch the 8192 rate and moves/game,
  and compare at paired blocks, never on the score mean alone.

## Open: corner discipline (#379, user's own reading of the games)

The user watches the games and says the max tile usually leaves the corner before the game ends, and
that this is what kills the run. Filed as issue #379. Implemented but not yet measured: `corner_weight`
in `ValueOptions`/`Depth`/`Search`, subtracted from every leaf whose highest tile is not in a corner
(`maxTileHoldsCorner`, applied after the symmetric averaging because it is diagonal-invariant, and mixed
into the leaf cache key only when nonzero so old keys and golden values are untouched). Rows 33/34 are
`phase_h4` at weight 1 and 3, i.e. 1000 and 3000 score points of one-move value.
- Sweep first (cheap): weights 0.3 / 1 / 3 on row 8's base at 100 games, then the winner on h4c3 (row 31)
  because that is the cheap endgame row. Cost is a leaf comparison plus four cell reads, so it should not
  move ms/move measurably.
- The risk is the corner costing mobility: `corner_weight` also fires on boards where the corner is
  occupied by a *small* tile or where leaving it is the only legal progress, so watch 8192 rate and
  moves/game, not only the score.
- If it works, the product wiring is one more `ValueOptions` field in `chooseOne`'s `.nn3e` arm, and
  `wasm.policies` needs a new entry rather than a changed one.
- Unmeasured and cheap: the *value delta* the net itself assigns to corner vs non-corner, i.e. whether
  the net already prices this and the search loses it, or the net never learned it at all. A test with
  `forward` on a board and its corner-rotated twin answers that in seconds and decides whether the
  penalty should be a leaf term (net blind) or a deeper reward fix (net optimistic).

## 終盤深さ: h4 で確定、その先は無い（#137, #142, #144-#147）

3つの独立レンジ、すべて 20 games/block のペア比較（deep3 を基準に）:

| 行 | 政策 | 5000..5220 (12 blk) | 6000..6220 (12 blk) | 9000/9700 (holdout) | leaves/move |
|---|---|---|---|---|---|
| 15 | deep3 | **157,198.6** | — | 157.1-158.3k | 8,057 |
| 8 | h4 (nn3e) | **161,150.8 (+3,952, t=1.53, 8/12)** | 159,953.3 | 161.9k (+4,185) | 14,065 |
| 43 | h5z (5-ply @0) | 159,983.4 (+2,785 over deep3, **−1,167 vs h4**) | — | — | 19,131 |
| 42 | h5n (5-ply ≤1) | — | — | 164.6k（9000 の 1 ブロック依存） | 35,516 |
| 29 | h5 (5-ply ≤2) | — | — | 165.6k（同上） | 74,507 |
| 41 | h4w (4-ply ≤3) | — | — | 160.0k（−1,286 vs h4） | 20,912 |

**結論: 深さの軸は h4 で閉じた。** 5-ply 系はどれも「9000-9080 レンジの病的ブロック 9060
(h4 が 142,877.8、他レンジでは ~160k) を救う」ことだけで勝っていた。レンジを変えると再現しない。
6-ply (@0) は 4 ゲームのプローブで 152,663 / 85,295 leaves/move (h5z の 4.5x) — 費用も悪化。

**測定ルール（今日学んだ、今後必ず守る）**
- **5 ブロック (9000-9080) のスクリーニングは汚染されている。** 9060 が外れ値なので、深い探索ほど
  良く見える。スクリーニングは 12 ブロック以上、または 5000+/6000+ のレンジを使う。
- 隣接レンジでも sd が 6k 前後あるので、+4k の効果を t>1.5 で見るには 10 ブロック以上必要。
- `.auto/suite.sh` は実行ごとに専用ログディレクトリを掘るようにした（`rm -rf` が並走中の
  別スイートのログを消し、5 時間分の計算が FileNotFoundError で消えたため）。スイートの並走は禁止。

## 残っている軸

- **net 本体**（最大のレバー）。deep3 も h4 も同じ重みなので、重みが +4k 動けば全部に乗る。
  ただし訓練側は lr/schedule/games/fresh-init/容量/特徴量/conv/hybrid/reward-shaping 未検証のうち
  表現系は全部負け。**報酬系（reward shaping）だけが未測定**。
- **`ranking.json` の再生成**（アイドルマシン必須。799 CPU 分で未完了だった）。nn3e を載せる。
- **docs/solver-history.md の #137-#147 追記** と nn3e の +4,945 コメントの是正。

## 報酬系: 決着（#148 → #150 で撤回）

`-Dshaping=B`（空きマスポテンシャル）と `-Dstep=S`（1 手ごとの定数ボーナス）を実装したが、
**#148 の +7.1k は再現しなかった**。20k ゲート（12 ブロック 5000..5220、240 ゲーム、2-ply）:

| 条件 | 点数 | 読み |
|---|---|---|
| 対照 | 65,344.8 | — |
| 補正済みポテンシャル（本当の potential shaping） | 60,012.8 | **−5,332** |
| 1 手定数ボーナス 0.00625 | 67,442.6 | +2,098 |
| 未補正ポテンシャル（#148） | 72,459.5 | 再現せず |

- 未補正版は「毎手 +B/16」を足していただけで、ポテンシャル型ではなかった。そのドリフトが
  300k 本番を 49,800 ゲームで発散させた（補正版は 100k 安定）。
- **本当のボトルネックは訓練の当たり外れ**: 各条件は 1 回の訓練だけ。docs にあるとおり
  20k の単発訓練は 23k〜134k まで振れる。ゲーム数を増やしても訓練分散は消えない。
  → 訓練側の変更を判定するには **条件あたり最低 3 シード**（100k なら 1 条件 25 分 × 3）。

## 次にやるなら

- 訓練側の変更を試すなら 3 シードで。100k × 3 = 約 75 分/条件。安い順: lr 微調整、batch の
  sqrt 則の再確認、`-Dstep` の再現（3 シード）。
- 探索側は h4 で閉じた（3 レンジで +2〜4k、再現済み）。5-ply 系は再現せず。
- 未着手: `ranking.json` の再生成（アイドル必須）、`docs/solver-history.md` の #137-#150 追記。

## ヒンジ調査（#152-#154、2026-11-29）— 終盤評価の作り方について分かったこと

`zig build diag-play -- hinge <games> <seed> <weights> <from_move> <count> <step> [tail_base]`
が、ある盤面から 4 方向を強制して最後まで打ち、その方向の最終スコアと
afterstate の特徴（empties / ladder / equal / corner / mass / big / top4）を出す。

確定した事実:
- 盤面が詰まった地点での 4 方向の差は**平均 25,000〜30,000 点**（無視できない）。
- しかし**同じ盤面を別の出現列で打ち直すと勝つ方向が変わる**（5 局面中 4 局面で反転）。
  → 1 回のサンプルでは「手の良し悪し」は見えない。出現運が支配的。
- 8 本の出現列で平均すると期待値の差は安定する（局面 1: D/R 169,058 vs L 134,474 が 8/8）。
  → **期待値には技能があり、サンプルには ~10,000 点のノイズがある**。
- 静的特徴は当てにならない（argmax 一致: mass 6/9, corner 5/9, empties 4/9）。
- 末端評価に足す係数は**値のスケールで測る**こと: 1.0 = 1,000 点。0.02 は 20 点で無意味、
  1.0 にすると探索が壊れる（ladder 1 → 72,914、3 → 7,132）。この系統は閉じた。

次に試す価値があること（未着手）:
- 終盤用の**生存予測器**を枝の結果から教師あり学習する（`hinge` の出力がそのままラベル。
  盤面 → 残り手数 / 最終スコア。末端口グではなく rerank 用の小型モデルとして）。
- 終盤で `V` の代わりに **K 本の出現列平均**（root で K サンプル）を使う。1 サンプルの
  ノイズが ~10,000 点なので、平均すれば選択が変わる可能性がある（コスト K 倍）。
- 序中盤（8192 以前）は運の支配が弱いので、そこでの改善は h4 と独立に積める。

## 終盤の深さは h4 がピーク（#155、2026-11-29）

| 行 | 内容 | コスト | 5000..5220 の 12 ブロック |
|---|---|---|---|
| 15 | deep3 | 8.1k leaves/手 | 157,198.6 |
| 8 | **h4（nn3e、出荷中）** | 14.1k | **161,150.8** |
| 43 | h5z（0 空きだけ 5 手） | 19.1k | 159,983.4 |
| 42 | h5n（1 空きから 5 手） | 34.7k | 162,739.0（9 ブロック、対応差 +693） |
| 30 | h4f（4 手全幅） | 21.1k | 157,959.0（9000 系） |

→ h4 より深くしても対応差は 0〜−1k。**深さはここで打ち止め**。
注意: 9000-9080 の 5 ブロックは h4 の外れ値ブロック（9060 = 142,877）を含むため、
そこだけ見ると深い行が +3〜4k 良く見える。画面判定は 12 ブロック以上で行うこと。

残っている唯一の未着手領域: 終盤の末端評価を「生存手数」で学習する（`hinge` の出力がラベル）。
コストは 1 ラベル = 終局までの 1 プレイアウト（約 8 秒）なので、数千件で数時間。

## 盤面の形から終盤の勝敗は読めない（#157、2026-11-29）

71 局面 × 最大 4 方向 = 252 分岐を h4 で終局まで打ち、構造特徴から分岐の最終スコアを
当てられるかを測った（出現列は局面ごとに固定なので方向だけが違う）。

- 10 特徴の ridge（leave-one-position-out）: **rho = 0.168**、permutation null（200 回）は
  mean −0.011 / sd 0.095 → **z = 1.9**（有意と言えない）
- 単一特徴では決定局面（スプレッド >5k）で最高 57%（corner 31/54）、ほぼ偶然
- 分岐の最終スコアは同点が非常に多い（18 局面中 15）＝ 数手で同じ盤面に収束する

→ 「構造から評価式を作る」道は**数値で閉じた**。末端項をこの特徴で作ってもノイズ内。
次に残るのは生の盤面表現を使う学習（生存ラベル）だけで、ラベル生成は 1 件 ≈ 8 秒。

## Open: 危険度で深さを配る（issue #382-#385、2026-11-29）

空きマス基準の深さ拡大は全部外れた（h4b +576 at 1.80x #160、h4w -1,286 #142、h5z -1,167 #145、
h5n +693 at 2.5x #155、h4f -3,361 #137）。残るのは「なぜ深くするか」を測る形:
- #382 出現 4 のギャップで尾だけ full width（1.1-1.2x 見込み）
- #383 深さ k と k+1 の不一致で 1 手追加、マージンは実スケール 1-10 単位（#188 の 0.05 は 200 倍小さかった）
  → **測定済み（不採用、run 161）**: pad 1 は 4 ブロックで −4,991.9（t=−2.78）、0.5/1/3 が同じ手を選ぶ＝
  マージンは閾値として機能せず毎手発火する。行 51–53 は #385 用に残置、既定は 0。
  → **測定済み（不採用、run 161）**: pad 1 は 4 ブロックで −4,991.9（t=−2.78）、0.5/1/3 が同じ手を選ぶ＝
  マージンは閾値として機能せず毎手発火する。行 51–53 は #385 用に残置、既定は 0。
- #384 探索信号（top2 gap / spawn gap / ply 一致 / leaf 分散）で「決まる局面」を検出
- #385 時間予算で配る anytime 化（速さを買う。p95 -20% が目標）
測り方: BASE=5000 NSEEDS=12 GAMES=20 = 240 局、h4 161,150.8 とペア。採用は +1,500 かつ t>=2、
追加範囲 6000-6220 で同符号、コスト 1.3x 以内。

## 計測基盤の注意（#159 で判明）

`.auto/suite.sh` は `GAME2048_THREADS`（既定 2）と `GAME2048_ROOT_THREADS=1` を渡す。これが無いと
1 プロセスが eval のゲームを 8 スレッドに分け、MAXJOBS=4 で 32 スレッドになって 240 局が 6 時間で
1 ブロックも終わらない（実測）。今は MAXJOBS=4 × 2 スレッドで 240 局 97 分。
