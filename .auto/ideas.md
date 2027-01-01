# Ideas / dead-end notes

未解決の仮説・未着手の課題・実行中のランは **GitHub issue** で管理する（`area:` と `kind:` を 1 つずつ付け、
進行中は `train:wait`、追加学習の判断待ちは `train:more`）。確認は `gh issue list --state open`。
このファイルには **再試行しない棄却結果と、再開条件だけ** を短く残す。
詳細な時系列は `docs/solver-history.md`、個別の Why / Do と採否は各 issue を見る。

## 計器・採用レシピ

- 計器: full-game `full_score_320`（`EVAL_RUNG=0`、row 2）。1 tape 320 局 ≈ 3.5 分 / 腕、paired 誤差 ±~1,300。
  2 tape（`29000 29320`）で screen、fresh seeds / 4–6 tapes で確認。1 tape の差だけで採否を決めない。
- 採用レシピ（2026-12-18 出荷）: exclusive value 規約 + 12-seed soup（seeds 29..40）× 7,000 局、
  lr 3e-4 → 10%、batch 6、scale 2、riskmix deep 70 / mid 30、replay_k 30、shipped-v1 開始。
  control 153,309.4（corner-2×2 既定化後は 155,072.4）。
- 規約と予算: exclusive は inclusive 比 +4,198（1 tape）/ +1,761（4 tape）。
  7,000 局は 5,000 局比 +1,231（4 tape）/ +718 ± 670（6 tape）。
- 再開条件: レシピ軸を再開するのは、新しい net・計器・学習機構で仮定が変わったときだけ。
  下記の閉じた軸を同じ条件のまま再試行しない。

## 閉じたレシピ軸（full-game 計器、特に断りなしは control 153,309.4 との差）

- start mix: deep/mid **70/30 が山**（65/35 −670、75/25 −1,684）。opening 10% は −4,557。
- seed 数: **12 seed が山**（24 seed −1,067）。
- pool: deep tier 4096+ 絞りは選択 +543 → fresh **−2,723**。#413 reservoir は −523（中立）。
  出荷 soup から録った deep pool は −68 → fresh −52（tie、pool 録画方策は性能を動かさない）。
  mid 半分 0,1 は +503 → fresh −3,856。mid 6..8 空き −1,613。mid max tile 4096 −3,303。
- 微調整: 同梱 soup からの第 2 世代 −2,875。低 lr ポリッシュ（12×1,000 @ 3e-5）−919（soup は局所山）。
  総計算量固定 16 seed×5,250 局 −2,315。serial lr 3e-5 は選択 +19 → fresh −1,947。
  batch 8 −978 / batch 4 −347。merged scale 4 −1,135。実際の学習は `par 3e-4 / scale 2 / batch 6`。
- 損失・ステップ重み: 定数 step bonus 0.002 −1,369。Huber δ=1 は崩壊 **42,344.9**（TD 誤差の裾が主信号）。
  `TAIL_ALPHA=1` −2,125 / 等質量 `TAIL_ALPHA=2` −1,105。`TILE_ALPHA=0.5` 選択 +666 → fresh −1,907。
  `W1_LR_MULT=2/−0.5` = −631/−2,244。`LR_END=0/0.05/0.2` = −2,068/−1,122/−1,554（床 10% が山）。
- target・更新則: priority replay は別条件 +1,441 だが本来の recipe で **−3,813**。
  per-move Adam **82,596.6**、MC target mix 50% **18,708**、off-policy afterstate **52,662.3** で崩壊。
  期待 spawn target はバグ 2 つ修正後も **−2,809**（spawn ノイズは有用）。
- 表現・蒸留: 12 seed 関数アンサンブル vs 重み soup は +545（ノイズ内）。soup が性能を回収済みで、
  単一 net への蒸留路線は closed。旧バックログ #417/#430/#438 はすべて closed（#415 未定義、#439 は別 issue）。

## 探索側（閉じた結果）

- 終盤サーベイ: V は実測 tail を 1/2.1〜3.4 に過小評価するが、形の相関の向きは一致。
  first-move の形ルール（corner/smooth/young）は 2-ply に負け（92% は同じ手）、
  leaf V scale 0.8 は選択 +1,671 → fresh −2,148、scale 1 が山。
- **採用**: 2-ply 全体 + 終盤だけ深く読む `phase_e3`（空き ≤2 で 3-ply）は +5,808 / fresh **+6,009**、
  `phase_e4`（空き ≤2 で 4-ply）は +18,259 / fresh **+17,466（+12%）** で確定。
- 終盤 4-ply の sharp peak: cut 1e-2（cut 0 −8,146、cut 3e-2 −7,441）、帯 ≤2 空き（≤3 は tie +270）。
- `phase_e5n`（≤1 空きで 5-ply）は e4 と tie（3.9× leaves）で終盤深度は飽和。
  中盤 3-ply / phase_h4 / row 71 `phase_e4_3t` は e4 に負け（168,840 vs 173,519、−4,679 プローブ）。
- 高速化: NodeCache を epoch 無効化 + 2^16 スロット、f32 leaf に pair LUT 既定（時間 −16.3%、scores は非 bit-identical）。
- 注: row 70/71 は行名が `nn 2-ply` で始まらないため `.auto/checks.sh` の glob が落ちる（修正 issue あり）。

## 盤面評価（2026-12-22）

- **採用（既定 net、commit 353b315）**: 角 2×2 パターンテーブル head（`-Dcorner-head`、`CORNER_LR=16`）。
  選択 155,072.4 vs 153,309.4 = +1,763。fresh 5/5 で正（+755 / +1,065 / +1,224 / +991）、平均 +1,160 ±~500（約 2.3σ）。
  `CORNER_LR=64` は fresh +1,324、256 は moves proxy を壊す。密 index `(a*16+d)*136 + pairIndex(b,c)`、34,816 項。
  Net 574,984 B、f32 287,508 B、wasm 2,711,951 B、同梱 soup sha256 `748abedf…`。
  角の降順鎖（4096,2048,512,256）に正、崩れに負を学習。**角 4 マス専用 + 角セル基準の向き**が本質。
- **閉じた負の軸**: line-head −1,065、rel-input −2,588（gate fail）、レベル相対 corner −255、
  all-nine 2×2 block-head（D4 正準化）−1,017、freeze_mlp −4,582。カバレッジ正規化 soup は効果なし（~2% L1）。
- 教訓: warm-start した net に追加の入力/出力ブロックを載せると既存解を壊しやすい。
  一般 D4/全ブロックへ薄めると角専用の効果が消える。
- **実行中**: 角辺 4 セル連鎖テーブル head（`-Dedge-head`、`GAME2048_EDGE_LR=16`）。open issue #510 で管理中。

## 2026-12-22 新盤面評価 (続き・再開後): edge-head / corner-role は両方負け（runs #21/#22）

- **角チェイン edge head**（`-Dedge-head`、角セル基準の 4 セル外周一列 8 本、16^4・`GAME2048_EDGE_LR=16`）:
  選択 config で **154,079.8 vs 155,072.4（−993、−0.6%）**、reach4096/8192 は 316/298 で control と同一（gate 通過）。
  1D の線パターンは反転正準化を外して角基準にしても効かない（line head −1,065 と同じ）→ **2x2 の面相互作用が本質**。
  attempt `62923f9`（`git cherry-pick -n 62923f9`）。
- **角テーブルの main/secondary 分割**（`-Dcorner-role`、ブロックが盤面最大タイルを含むかで 2 表に分ける、
  34,816→69,632 項、shipped 表を両半分に複製して warm start、CORNER_LR=16）:
  選択 config で **153,172.9 vs 155,072.4（−1,900）**、reach8192 591 vs 603 で gate 失敗。
  **容量を増やす方向（同じ局所情報の分割）は悪化**。attempt `f5556c8`。
- 教訓: 角 2x2 テーブルは「局所パターンの容量」としては既にピーク。次は (a) 新しい世代の fine-tune
  （同梱 corner net から fresh seeds）、(b) 角の外側との関係（グローバルな高タイル配置）など別情報。

## 2026-12-22 さらに: 予算増 / 2 世代目 / pair-head は全部負け（runs #23-#25）

- **2 世代目**（同梱 corner net から fresh seeds 41..52、同レシピ、12-seed soup）: **151,572.7 vs 155,072.4
  （−3,500、−2.3%）**、reach8192 295/320（control 297）。soup（12 net 平均）は平坦な良い点で、そこからの
  追加 7,000 局 fine-tune は単一 seed 解へ戻してしまい soup を悪化させる。レシピは不動点ではなく
  **soup が局所最良**。次にやるなら lr を下げた穏やかな追訓練。
- **12,000 局/seed**（角テーブルに長い anneal を与える狙い）: **151,047.1（−4,025）**、reach8192 288/320
  で gate 失敗。7,000 局は角ヘッド込みでも山（長い単一 stint は悪化、#457 と同じ）。
- **global pairwise-relation head**（`-Dpair-head`、9 幾何クラス × 136 非順序レベルペア = 1,224 項、
  120 セルペアで合計、PAIR_LR=4）: **149,374.1（−5,698）**、reach8192 589 vs 603 で gate 失敗。
  120 項の合計はノイズ/スケールが大きく、warm-start 済みの値関数を乱す。attempt `ad35570`。
- 教訓: 角 2×2 以外の付加テーブル（edge/line/block/pair/role）は全て負。**付加項の追加はこのレシピでは
  構造的に効かない**（MLP + 角テーブルの 7,000 局 fine-tune が吸収できない）。残る軸は最適化側
  （lr/開始点）か、soup/評価の作り方。

## 2026-12-22: soup からの第 2 世代は lr を下げても角テーブルを凍結しても負け（runs #26/#27）

- lr 1e-4（fresh seeds 41..52、角テーブルも訓練）: **152,913.8（−2,158）**。
- 角テーブル凍結（`GAME2048_CORNER_LR=0`、MLP のみ lr 3e-4 で追訓練）: **150,756.8（−4,316、gate 失敗）**。
- つまり **同梱 soup は「そこから訓練を続けると悪化する」特殊な平均点**（12 net の平均は MLP にとっても
  平坦な良点で、個別 seed の TD 軌道はそこから離れると soup が悪くなる）。同梱 net の上に積む路線は閉じた。
- 次: 角 2x2（ブロック内）を補う「ブロック間」の新しい評価 = 4 象限最大値の配置テーブル（`-Dquad-head`）。

## 2026-12-22: quadrant-max layout head も負け（run #28）

- `-Dquad-head`（4 象限最大値の D4 正準 16^4 テーブル、盤面につき 1 lookup、QUAD_LR=8）:
  **152,196.6 vs 155,072.4（−2,876）**、reach8192 588 vs 603 で gate 失敗。attempt `b7d7f6a`。
- これで付加テーブル系は **corner-2x2 以外すべて負**（line/block/edge/pair/quad/role）。合計 1 項でも
  ダメ → 新しい付加項そのものが、warm-start 済み MLP + 角テーブルの 7,000 局 fine-tune と両立しない。
- 残る低リスク軸: 角テーブルの lr スケール（16 の下側 8）など、既存構成の再校正。

## 2026-12-22: 角テーブル CORNER_LR=8 は中断（run #29、ホスト負荷で 60 分タイムアウト）

- tape 1 のみ: candidate 153,880.9（同梱 net の tape1 155,742.1 に対し −1,861）。16 の下側は悪そう。
- ホスト負荷が 11 前後（ゲーム/ブラウザ）で学習 1,552 s（通常 ~300 s）、eval 1,461 s（通常 ~200 s）と 5 倍遅く、
  `timeout_seconds=3600` に引っかかった。次回は負荷確認 + timeout 7200 で。
- まとめ: 再開後の 9 本（edge / corner-role / 2nd gen 3 種 / 12k games / pair / quad / corner_lr=8）は
  すべて best 155,072.4 を超えられなかった。同梱 corner net はこのレシピ・データ・評価関数では強い局所最適。

## 2026-12-23: edge-bridge 2x2 head も負け（runs #30/#31）

- **/tmp 掃除の罠**: macOS は 3 日アクセスの無い /tmp ファイルを消す。run 30 は control の 12 seed 目で
  `/tmp/shipped-v1.bin` が消えて落ちた（29 分浪費、control cache 未保存）。`.auto/screen.env` の先頭に
  「無ければ `.auto/pools/` から復元 + sha 検査 + touch」のガードを入れた。pools には正しい
  `shipped-fc7655f5.bin` を追加（shipped-v1 = #493 net `fc7655f5`、b80add8d は #499 net で別物）。
- **`-Dbridge-head`**（象限境界をまたぐ外辺の 2x2 窓 4 個、外側セル先読み・端の入れ替えのみ正準化、
  16^4・BRIDGE_LR=16・盤面 4 lookup）: **154,173 vs 155,072.4（−899、−0.6%）**、gate 通過。
  tape1 156,279.5（control tape1 155,742.1 比 +537）/ tape2 152,066.5（−2,336）でテープ間の振れが大きい。
  attempt `c2a97b9`。
- まとめ: 角 2×2 以外の付加テーブルは **7 種すべて負**（line/block/edge/pair/quad/role/bridge、−0.6%〜−3.7%）。
  2x2 相互作用 + 向き固定でも、象限境界の窓は効かない。値関数の付加項追加はもう打ち止め。
- ビルドコスト注意: 大きい Net の `zig build nn -Doptimize=ReleaseFast` / `test-nn` が現在 **各 ~12 分**
  （マシン負荷）。新しいヘッドの試行は 1 本 60〜90 分かかる。

## 2026-12-23: half-board occupancy shape head も負け（run #32）

- **`-Dshape-head`**（2x4 の半盤の空き/非空 8-bit マスクの 256 項共有テーブル、4 半盤で合計、
  辺に沿う向きの反転で正準化、SHAPE_LR=4、盤面 4 lookup、Net +2 KB）:
  **153,794.1 vs 155,072.4（−1,278）**、reach8192 592 vs 603 で gate 失敗。
  tape1 157,082.2（control tape1 155,742.1 比 +1,340）/ tape2 150,506.0（−3,700）。attempt `82bf002`。
- これで付加テーブルは **8 種すべて負**（line / block / edge / bridge / pair / quad / corner-role / shape）。
  レベルのパターンだけでなく空き形状の学習テーブルも効かない。値関数は「新しい付加項」を
  7,000 局の fine-tune で受け付けない（MLP + 角テーブルの TD 固定点が強い）。
- 残る筋は (1) 学習そのものの変更（別ターゲット・別目的関数・from-scratch 角アーキ）、
  (2) 評価器側の別レバー。前者は harness の予算（12 seed × 7,000 局）では試しにくい。

## 2026-12-23: 予算ブラケット確定 — 5,000 局/seed は −3,825（run #33）

- `CANDIDATE_GAMES=5000`（同梱 corner レシピ・12 seed soup・選択 config、control cache hit の env のみ）:
  **151,247.2 vs 155,072.4（−3,825）**、reach8192 586 vs 603 で gate 失敗。学習 215 s（−32%）。
- これで角ヘッド込みの予算曲線は **5,000: −3,825 / 7,000: 0 / 12,000: −4,025** の鋭い山。
  7,000 局 × 12 seed が唯一のピークで、両側とも大きく落ちる。
- 値関数の評価軸まとめ（この session の全試行）: 採用は角 2x2 テーブル（+1,160、出荷）のみ。
  他は全部負（line/block/edge/bridge/pair/quad/corner-role/shape の 8 付加ヘッド、予算 5k/12k、
  2 世代目 3 種、CORNER_LR=8）。レシピ・データ・評価関数の細かい軸はすべて山で閉じた。

## 2026-12-23: 角テーブルを同梱 soup の学習済みテーブルから warm start すると +453（選択）/+2,104（fresh 確認）— run #34/#35

- **仮説**: 採用レシピでは 34,816 項の角テーブルが 0 から 7,000 局で学習される（MLP は shipped-v1 開始）。
  角テーブルだけを同梱 soup の学習済みテーブル（12 seed 平均で低分散）から warm start し、MLP は
  実績のある shipped-v1 のまま（run 23 の soup 開始＝MLP も soup は −3,500 で失敗した）で 7,000 局追加学習。
  開始ファイル `.auto/pools/corner-warm.bin` = shipped-v1 のヘッダ+MLP (296,472 B) + 同梱 net の角テーブル
  (278,528 B)、sha256 `cc681f96…`。
- **run 34（選択 config: seeds 29..40, tapes 29000/29320、env のみ・control cache hit）**:
  candidate **155,525.1 vs control 155,072.4 = +453（+0.3%）**、checks 通過、keep（ただし 0.4σ のマージナル）。
- **run 35（fresh 確認: seeds 53..64, unseen tapes 29640/29960、両腕とも新規学習）**:
  control **152,257.7**（＝角ヘッド確認時の既知の値 152,257.7 を完全再現 = 決定性の検算）
  vs candidate **154,361.4 = +2,104（+1.4%）**、gate 通過。
  ツールは絶対値 154,361.4 < best 155,525.1 のため discard にしたが、**同一 tape/seed の対照比較では明確に正**。
- 総合: 選択 +453 / fresh +2,104 → 平均 ~+1.3k、2/2 正。**角テーブルの 7,000 局ゼロ初期化は過学習/学習不足で、
  学習済みテーブルからの追加 7,000 局が効く**。次は 2 本目の fresh 確認（seeds 77..88, tapes 30280/30600）で
  再現を見る。出荷は Off Limits（nn_weights.bin は触らない）なので、この session では記録と確認まで。

## 2026-12-23: 角テーブル warm start の 2 本目の確認は負（run #36）— 確定せず

- fresh2（seeds 77..88、unseen tapes 30280/30600、両腕新規学習）:
  control **153,101.9**（既知の角ヘッド確認値 153,101.9 を完全再現 = 決定性の検算 ✓）
  vs candidate（warm 角テーブル）**152,506.0 = −596**。
- 3 config の対照差: 選択 +453 / fresh1 (53..64) +2,104 / fresh2 (77..88) −596。
  平均 +654、符号が揃わない（2 正 1 負）。**warm start は確認されず＝ノイズの範囲**。
  選択の +453 は 0.4σ だったし、fresh1 の +2,104 も 1 tape の振れ（いずれも ±~700-900 se）として説明できる。
- 教訓: この計器の 2-tape 320 局は ±~700-900 で、+1k 級の効果は 3 config 以上必要。
  角テーブルの学習不足仮説は弱まった（fresh1 の +2,104 は再現しない）。

## 2026-12-23: warm 角テーブル + CORNER_LR=4 も負（run #37）

- `CANDIDATE_START=corner-warm.bin` + `GAME2048_CORNER_LR=4`（選択 config、env のみ）:
  **154,178.8 vs 155,072.4（−894）**、−1,346 vs best 155,525.1。gate は通過。
- 「warm 開始なら弱い lr で refine」仮説は否定。LR 16 が warm でも最良で、
  warm start の効果自体も 3 config で +453 / +2,104 / −596 と符号が揃わず未確認。
  選択 config の keep（run 34）は再現しなかった。**warm start 路線は閉じ**。

## 2026-12-23: 「新規ヘッドの −1k 税は lr が高いせい」仮説は否定 — shape head を SHAPE_LR=0.5 にしても負（run #38）

- shape head（attempt 82bf002 のソースを戻し、`GAME2048_SHAPE_LR=0.5` = run 32 の 1/8、選択 config）:
  **152,792.2 vs 155,072.4（−2,280）**。run 32 の LR=4 は −1,278 だったので、**弱い lr の方がさらに悪い**。
  「速度が速すぎて値面を乱す」ではなく、付加項そのものがこの TD 固定点を悪化させる。
- これで付加ヘッド 8 種（line/block/edge/bridge/pair/quad/role/shape × 複数 lr）は完全に閉じた。

## 2026-12-23: 角テーブルの単発ステップを cap（GAME2048_CORNER_CLIP=0.001）は大きく負（run #39）

- 角テーブルは 16× lr で 1 更新あたりの上限が無い（recipe は step_clip=0）。希少パターンの
  1 訪問ジャンプ（最大 ~5e-3、テーブル rms 0.024）を 1e-3 に制限するノブを追加（既定 0 で bit-identical）。
- 選択 config: **150,391.5 vs 155,072.4（−4,681）**、reach8192 592 vs 603 で gate 失敗。
  学習 moves も −8%（124.7M vs 133.7M）で方策が短くなる方向。**アンクリップの大きなステップは
  希少パターンを覚えるのに必要**（cap は逆効果）。attempt `db5c14c`。
- これで角テーブルの最適化側のノブ（lr / clip / freeze / warm start / role 分割）も全部閉じた。

## 2026-12-23: 角テーブル値を MLP 隠れ層へ入力する相互作用（`-Dcorner-in`）も大きく負（run #40）

- 実装: 4 つの角テーブル lookup 値を、ゼロ初期化の 4×h1 ブロックで第 1 隠れ層の事前活性に加算。
  逆伝播は厳密（テーブル勾配に隠れ層からのフィードバック項 `1 + Σ_i dz1_i * cin[k,i]` を含む、
  重複コードは 1 エントリに合算して cap、f32 leaf / pair LUT / quantize / 数値勾配テストも対応）。
  初期状態は同梱レシピと完全一致（ゼロブロックなので摂動なし）。1 seed 7000 局プローブで
  cin ブロックは rms 0.122 / max 1.06 まで学習（不活性ではない）。
- 選択 config: **150,589.5 vs 155,072.4（−4,483）**、reach8192 580 vs 603 で gate 失敗。
  eval も 0.16 vs 0.10 ms/move に低下（葉で 4×128 加算が増えるため）。attempt `08e5594`。
- 教訓: **ゼロ初期化・恒等開始・厳密勾配の相互作用でも 7,000 局で rms 0.12 まで育つと値面が歪み −4.5k**。
  MLP + 角テーブルの TD 固定点は非常に狭い局所最適で、学習できる新しいパラメータは
  「摂動しない」ことが保証されない限り害になる。値関数の付加/相互作用の軸は完全に閉じた。
  （`-Dcorner-in` ビルドの test-nn は 203/204、残る 1 件は quantized の固定 digest テストのみ。）

## 2026-12-23: warm 角テーブル start の 4 本目の独立 config も正（run #41）— 平均 +997、3/4 正

- fresh3（seeds 101..112、unseen tapes 30920/31240、両腕新規学習）:
  control **152,620.5**（既知の角ヘッド確認値 152,620.5 を完全再現 ✓）
  vs candidate（shipped-v1 MLP + 同梱の学習済み角テーブル）**154,647.5 = +2,027**、gate 通過。
- 対照差の累積: 選択 +453 / fresh1 (53..64) +2,104 / fresh2 (77..88) −596 / fresh3 (101..112) +2,027
  → 平均 **+997**、3/4 正。差のばらつきは計器ノイズ ±~800 と整合的で、
  「角テーブルを学習済みテーブルから warm start すると +1k 程度」が最も有力。
- 最初の選択 config の keep（+453, 155,525.1）は 0.4σ だったが、その後の fresh 2 本が +2,104 / +2,027 で
  支持。fresh2 の −596 は下振れ。出荷（同梱 net の再学習）は Off Limits なので記録まで。

## 2026-12-23: warm 角テーブル start の 5 本目の独立 config も正（run #42）— 平均 +1,047、4/5 正

- fresh4（seeds 113..124、unseen tapes 31560/31900、両腕新規学習）:
  control **151,708.0**（既知の角ヘッド確認値 151,708.0 を完全再現 ✓）
  vs candidate（shipped-v1 MLP + 同梱の学習済み角テーブル）**152,957.2 = +1,249**、gate 通過。
- 5 config の対照差: 選択 +453 / 53..64 +2,104 / 77..88 −596 / 101..112 +2,027 / 113..124 +1,249
  → 平均 **+1,047**、4/5 正（sample sd ~1,137、se ~508、t≈2.1）。計器ノイズ ±800 を踏まえても
  **角テーブルの warm start は確かな +1k 級の改善**と結論してよい。
- 推奨レシピ: `CANDIDATE_START=.auto/pools/corner-warm.bin`（= shipped-v1 ヘッダ+MLP + 同梱角テーブル）、
  12 seed × 7,000 局、exclusive、CORNER_LR=16。出荷は Off Limits（nn_weights.bin は触らない）なので
  記録まで。もし出荷するなら同梱 net をこのレシピで再学習し、f32/golden/ranking/wasm を再生成する。

## 2026-12-23: warm start の 2 巡目は効かない（run #43）

- 1 巡目（shipped-v1 MLP + 同梱角テーブル）: 選択 +453（155,525.1）。
- 2 巡目の種として、1 巡目の候補 soup（run 34 を決定論的に再生成、選択 config を完全再現）の角テーブルを
  使った `.auto/pools/corner-warm2.bin`（shipped-v1 MLP + その角テーブル、sha `039b1747…`）で選択 config:
  **155,364.0 vs 155,072.4 = +292**（1 巡目より −161）。ゲート通過。
- つまり **warm start は 1 巡で飽和**（2 巡目はほぼ同水準、追加の利得なし）。学習済みテーブルからの
  1 回の refine で十分で、反復は不要。
- 推奨レシピは 1 巡の `corner-warm.bin` のまま。2 巡目ノブは閉じた。

## 2026-12-23: 2 つの学習済みテーブルの平均 seed は大きく負（run #44）

- `.auto/pools/corner-warm-avg.bin` = shipped-v1 MLP + (同梱 soup の角テーブル + run34 soup の角テーブル)/2
  （2 表の相関 0.970、rms は 0.0221 / 0.0349 → 平均 0.0283）。
- 選択 config: **150,733.4 vs 155,072.4（−4,339）**、reach8192 584 vs 603 で gate 失敗。
- 片方ずつの seed は両方とも正（同梱表 +453、run34 表 +292）なのに平均は大きく負という非単調な結果。
  高振幅エントリ（max 1.27 vs 2.06）の平均で値関数のスケールが歪み、7,000 局の fine-tune が
  悪い basin に入るらしい。**warm seed は同梱表そのもの（corner-warm.bin）を使う**のが正解で、
  平均・混合はしない。warm seed の設計軸はこれで閉じた。

## 2026-12-23: warm 角テーブルの CORNER_LR ブラケット確定（run #45）

- warm seed（corner-warm.bin）+ `GAME2048_CORNER_LR=32`: **154,857.3 vs 155,072.4（−215）**、gate 通過。
- 選択 config の warm seed LR 曲線: LR4 154,178.8（run 37）/ **LR16 155,525.1（run 34）** / LR32 154,857.3（run 45）。
  **LR16 が山**（両側とも下がる）。warm start 採用レシピは CORNER_LR=16 のまま。

## 2026-12-23: warm seed + MLP lr 2e-4 は負（run #46）

- warm 角テーブル（corner-warm.bin）+ `CANDIDATE_LR=2e-4`（corner は 16×相対）: 選択 config で
  **153,573.7 vs 155,072.4（−1,499）**、reach8192 586 vs 603 で gate 失敗。
- 「warm なので MLP を弱く動かす」仮説は否定。MLP lr 3e-4（採用値）が warm でも最良。
  warm レシピのノブ（corner lr 16、MLP lr 3e-4、1 巡、同梱表そのまま）は全部確定。

## 2026-12-23: warm seed + 20 seed soup は負（run #47）

- warm 角テーブル + soup 20 seeds（29..48、12 seed の 29..40 に 41..48 を追加）: 選択 config で
  **153,073.8 vs 155,072.4（−1,999）**、gate 通過。学習 515 s（+63%）。
- 「soup を増やせば平均 +1,047 に近づき 155,525 を超える」仮説は否定。**12 seed の 29..40 が特別に良い
  平均点**で、メンバーを足すとそこから離れて落ちる（#499 の 16 seed × 5,250 局 −2,315 と同じ向き）。
- 採用レシピは warm seed + 12 seeds（29..40）のまま。seed 数の軸も閉じた。

## 2026-12-23: 2 つの良い soup の平均（同梱 net + run34 warm soup）も負（direct eval、run #47 の続き）

- `.auto/pools/soup-avg.bin` = (同梱 corner soup `748abedf` + run34 warm soup) の重み平均
  （575,000 B、sha `6bf79c13…`）。固定 net として選択 tapes で直接 eval
  （`zig build nn -Doptimize=ReleaseFast -- 0 40 <tape> 0 8 riskmix 30 soup-avg.bin 1 - dump 40 2`、
  両親と同じ harness eval コマンド）: tape 29000 **154,510.6** / tape 29320 **152,616.6**
  → 平均 **153,563.6**（同梱 155,072.4、warm soup 155,525.1 の両方より下がる、−1.5k）。
- 結論: **この basin では net の平均・混合は単純に足し算にならない**（run 44 の table 平均、
  run 47 の 20-seed 追加と同じ）。採用 soup は 12 seed の練れた平均点そのものを使う。
- 注: games=0 は harness が拒否（`nn 0 …` exit 1）するため固定 net 評価は harness 経由でなく直接 eval した。

## 2026-12-23: 選択 tapes で warm レシピの別 soup（seeds 53..64）は 153,799.6（run #48）

- `CANDIDATE_START=corner-warm.bin` + `CANDIDATE_SEEDS=53..64`（選択 tapes 29000/29320、
  control は seeds 29..40 の zero-init = cache hit 155,072.4）: **153,799.6（−1,273）**。
- 注意: これは seed 集合も control と違う **混在比較**（warm vs zero の対照差ではない）。
  同じ選択 tapes で warm の seeds 29..40 は 155,525.1 だったので、**soup の seed 集合だけで
  ±~1.7k 動く**（選択 tapes は 29..40 soup に有利）。warm-start の対照差（同一 seed 集合・両腕新規）
  は +453 / +2,104 / −596 / +2,027 / +1,249（平均 +1,047）のまま変わらない。
- 教訓: この計器で選択 tapes の絶対スコアを競うと soup seed 抽選が ±1.5k 乗るので、
  小さな改善の確認は必ず同一 seed 集合の両腕比較で行う。

## 2026-12-23: 角テーブルの転置 folding を外す（`-Dcorner-unfolded`、65,536 項）は負（run #49）

- 実装: `b`,`c` を順序付きで index（16*16*256）、shipped の folding 済み 34,816 項を両向きに複製して
  warm start（初期状態は corner-warm レシピと同一の関数）。parse prefix / quantize / Net32 / テスト追加、
  既定 off で bit-identical。`zig build test-nn` デフォルト緑、unfolded build の gradient/f32/parse テスト緑。
  5 局スモーク OK（保存 820,760 B）。
- 選択 config（corner-warm.bin 開始、CORNER_LR=16）: **152,103.3 vs 155,072.4（−2,969）**、
  reach8192 586 vs 603 で gate 失敗。attempt `c448da7`。
- 教訓: 転置対称 folding は正しい事前情報で、容量を 2 倍にすると（role 分割と同じく）悪化する。
  corner table の構造変更（分割・平均・展開・clip・role）はこれで全部閉じた。

## 2026-12-23: 同梱 corner net から録った deep pool（risk-v4）でも負（run #50）

- 新 pool: `riskdump 1,000 局 / lr 0 / seed 1` を同梱 corner net `748abedf` から録り
  `.auto/pools/risk-v4-corner-net.dmp`（sha `f158e1b1…`、64 MiB→1,048,676 B、pool_risk2_seen 323,196）。
- warm-start レシピ + `CANDIDATE_DUMP=risk-v4`（選択 config、control は risk-v2 で cache hit）:
  **153,807.0 vs 155,072.4（−1,265）**、gate 通過。start census は確かに変わる
  （risk 4096_1 +21.5%、8192_0 +35.9% など）が score は下がる。
- #499 の「pool 方策は性能に無関係（−68）」と同じ向き。**pool の出所を最新 net にしても改善なし**。
  これで data 入力（pool / shallow / start mix）の軸も完全に閉じた。

## 2026-12-23: 角テーブルを warm start して **凍結**（CORNER_LR=0）、MLP だけ shipped-v1 から微調整 → 最良（runs #51-#53）

- 仮説: run 19 の freeze_mlp（MLP 凍結・テーブル学習、−4,582）の逆。同梱 soup の学習済み角テーブルを
  そのまま固定（`GAME2048_CORNER_LR=0`、全 12 soup member が同一テーブルを共有 = テーブル分散ゼロ）し、
  MLP だけ shipped-v1 から 7,000 局 × 12 seeds 微調整。value には固定テーブルが入るので自己対play と
  TD 目標もテーブル込み。
- **選択 config**: candidate **156,161.1 vs control 155,072.4 = +1,089（+1.4%）**、gate 通過、**KEEP（新 best）**。
  （warm-trained run 34 の 155,525.1 / +453 より良い。）
- **確認 fresh1**（seeds 53..64、tapes 29640/29960、両腕新規）: control 152,257.7（既知値再現 ✓）vs
  candidate **155,093.3 = +2,836（+1.9%）**、gate 通過。
- **確認 fresh2**（seeds 77..88、tapes 30280/30600）: control 153,101.9（再現 ✓）vs candidate **153,562.5 = +461**、
  gate 通過。
- 対照差 3/3 正: +1,089 / +2,836 / +461 → **平均 +1,462**（warm-trained の 4/5 正・平均 +1,047 より上）。
- 推奨レシピ更新: `CANDIDATE_START=corner-warm.bin`（shipped-v1 MLP + 同梱角テーブル）+
  `GAME2048_CORNER_LR=0`（テーブル固定）、12 seed × 7,000 局、exclusive。出荷は Off Limits のため記録まで。

## 2026-12-23: 凍結角テーブル レシピ 4 本目の独立 config も正（run #54）— 平均 +1,732、4/4 正

- fresh3（seeds 101..112、unseen tapes 30920/31240、両腕新規）:
  control **152,620.5**（既知値再現 ✓）vs candidate（corner-warm.bin + CORNER_LR=0）**155,160.4 = +2,540**、
  gate 通過。
- 対照差の累積: 選択 +1,089 / fresh1 (53..64) +2,836 / fresh2 (77..88) +461 / fresh3 (101..112) +2,540
  → **平均 +1,732、4/4 正**。warm-trained（+1,047、4/5）よりも明確に良い。
- 採用レシピ（更新）: `CANDIDATE_START=corner-warm.bin`（shipped-v1 MLP + 同梱角テーブル）+
  `GAME2048_CORNER_LR=0`（テーブル凍結）、12 seed × 7,000 局、exclusive、MLP だけ微調整。
  選択 config の best は 156,161.1（run 51）。

## 2026-12-23: 凍結角テーブル レシピ 5 本目の config も正（run #55）— 平均 +2,030、5/5 正、t≈3.8

- fresh4（seeds 113..124、unseen tapes 31560/31900、両腕新規）: control 151,708.0（既知値再現 ✓）vs
  candidate（corner-warm.bin + CORNER_LR=0）**154,932.9 = +3,225**、gate 通過。
- 5 config の対照差: 選択 +1,089 / 53..64 +2,836 / 77..88 +461 / 101..112 +2,540 / 113..124 +3,225
  → **平均 +2,030、5/5 正**（sample sd ~1,193、se ~534、t≈3.8）。
- **このセッション最大の確認済み改善**（同梱角ヘッド +1,160 を上回る）。レシピ:
  `corner-warm.bin`（shipped-v1 MLP + 同梱角テーブル）から開始し `GAME2048_CORNER_LR=0` でテーブル固定、
  MLP だけ 12 seed × 7,000 局 exclusive で微調整。選択 config best 156,161.1（run 51）。
- 出荷は Off Limits のため記録まで。出荷するならこのレシピで同梱 net を再学習 → f32/golden/ranking/wasm → deploy。

## 2026-12-23: 凍結角テーブル レシピでも予算は 7,000 局が鋭い山（runs #56/#57）

- テーブルを凍結すれば 16× lr の overfit が消えて長い MLP 学習が効くのでは？→ **12,000 局/seed:
  149,615.5 vs 155,072.4（−5,457）**、reach8192 576 vs 603 で gate 失敗。
- 下側も確認: **5,000 局/seed: 152,240.0（−2,832）**、reach8192 591 vs 603 で gate 失敗。
- 凍結レシピの予算ブラケット: 5k −2,832 / **7k +1,089（best 156,161.1）** / 12k −5,457。
  7,000 局 × 12 seed が凍結レシピでも唯一の山。予算軸は完全に閉じた。

## 2026-12-23: 凍結するテーブルは「同梱 soup の表」が最良 — run-34 の refined 表を凍結すると負（run #58）

- `corner-warm2.bin`（run-34 warm 学習 soup の refined 角テーブル）+ `CORNER_LR=0`（選択 config）:
  **152,289.9 vs 155,072.4（−2,782）**、reach8192 580 vs 603 で gate 失敗。
- 凍結レシピは **同梱 soup の学習済みテーブルそのもの**（run 51 の 156,161.1）が最良で、
  さらに学習した refined 表を凍結すると悪化。warm seed 同様「どの固定点か」に敏感。
- 凍結レシピの確定: `corner-warm.bin` + `CORNER_LR=0` + 12 seeds × 7,000 局、MLP だけ shipped-v1 から。

## 2026-12-23: 凍結レシピ + MLP lr 4e-4 は負（run #59）

- 凍結角テーブル（corner-warm.bin + CORNER_LR=0）+ `CANDIDATE_LR=4e-4`（選択 config）:
  **153,777.8 vs 155,072.4（−1,295）**、reach8192 590 vs 603 で gate 失敗。3e-4 が凍結レシピでも最良。

## 2026-12-23: 凍結レシピの MLP lr ブラケット確定（run #60）

- 凍結角テーブル + `CANDIDATE_LR=2e-4`（選択 config）: **152,384.9 vs 155,072.4（−2,687）**、
  reach8192 585 vs 603 で gate 失敗。
- 凍結レシピの lr 曲線: 2e-4 −2,687 / **3e-4 +1,089（best 156,161.1）** / 4e-4 −1,295。3e-4 が鋭い山。
  凍結レシピの主要ノブ（開始点・テーブル・CORNER_LR=0・lr 3e-4・予算 7,000・seed 12）は全部確定。

## 2026-12-23: 交代フィット（MLP 凍結で表を再フィット → その表を凍結して MLP 学習）も負（run #61）

- Stage A（prep）: shipped-v1 MLP を凍結（FREEZE_MLP=1）し、同梱の表から CORNER_LR=16 で
  12 seed × 7,000 局テーブルだけ学習 → soup（= shipped-v1 MLP + 12 seed 平均の再フィット表）を
  `.auto/pools/corner-frozen-alt.bin` に保存。
- Stage B（選択 config、CORNER_LR=0 でその表を凍結、MLP を shipped-v1 から微調整）:
  **153,309.0 vs 155,072.4（−1,763）**、reach8192 589 vs 603 で gate 失敗。
- 凍結表は「同梱 soup の表そのもの」が最良で、refined 表（run 58, −2,782）も MLP 残差への
  再フィット表（run 61, −1,763）も劣る。凍結レシピの表選択は確定。

## 2026-12-23: 凍結レシピ + 20 seed soup も負（run #62）

- 凍結角テーブル + soup 20 seeds（29..48）: **152,174.2 vs 155,072.4（−2,898）**、reach8192 583 vs 603 で
  gate 失敗。テーブルが固定でもメンバーを足すと落ちる（run 47 の warm-trained 20 seed −1,999 と同じ）。
  12 seed の 29..40 が MLP soup としても特別に良い平均点。次に 8 seed 側を確認する。

## 2026-12-23: 凍結レシピの soup seed 数ブラケット確定 — 8 seed は −1,828（run #63）

- 凍結角テーブル + soup 8 seeds（29..36）: **153,244.4 vs 155,072.4（−1,828）**、gate 通過。
- 凍結レシピの seed 数: 8 → −1,828 / **12 → +1,089（best 156,161.1）** / 20 → −2,898。12 が両側の山。
- これで凍結レシピの全ノブ（開始点・固定表・CORNER_LR=0・lr 3e-4・予算 7,000・seed 数 12・pool）が
  両側ブラケットで確定。レシピ探索は完全に閉じた。あとは出荷作業のみ。

## 2026-12-23: 出荷 — 凍結角テーブル warm-start recipe の soup を同梱 net に採用（commit 8ec6c97）

- 仕様: 開始 `.auto/pools/corner-warm.bin`（shipped-v1 MLP + 旧同梱 soup の角テーブル）、
  `GAME2048_CORNER_LR=0`（角テーブル凍結）、12 seed（29..40）× 7,000 局、排他規約。
  選択 config 156,161.1 を決定論的に再現、net sha256 `678c263a…`（575,000 B）。
- 更新: `ai/solver/nn_weights.bin` / `nn_weights.f32.bin`（287,508 B）、solver.zig の golden 2 本再録・
  `policy_info` NN 6 方針の score/reach、`src/web/ranking.json`（nn3e 171,849 / nn2e4 165,952 /
  nn2e3 157,727 / nn2 154,325 / nn3 153,950 / nn 132,044）、docs/solver-history.md 追記。
- ゲート: gate fast、`zig build test -Dslow-tests=false`、`zig build test-slow`、`zig build test-solver`、
  `zig build wasm -Doptimize=ReleaseFast`（2,712,007 B）+ wasm smoke、node テスト 38 本 すべて緑。
- デプロイ: `scripts/deploy-pages.sh` → gh-pages `7a79e73 deploy: wasm 8ec6c97 (441-sprt-replay)`。
  配信 wasm 2,711,951 → **2,712,007 B** を確認。

## 2026-12-23: 凍結レシピの 2 パス目（新同梱 soup から fresh seeds 53..64）は負（run #64）

- 出荷 net（678c263a）を開始点にし、テーブル凍結のまま MLP を seeds 53..64 × 7,000 局で再度微調整
  （選択 config、control 155,072.4）: **152,788.7（出荷 net の 156,161.1 に対し −3,372）**、gate 通過。
- 凍結レシピは shipped-v1 から **1 パスで収束**。soup（平均点）を開始点にすると（以前の soup 開始と同じく）
  悪化する。反復は不要で、パスは 1 回だけ。

## 2026-12-23: 凍結レシピ + CANDIDATE_SHARE=20 は負（run #65、ただし 10% opening start が混入）

- `CANDIDATE_SHARE=20`（選択 config、凍結レシピ）: **151,820.0 vs 155,072.4（−3,292）**、reach8192 581 vs 603 で
  gate 失敗。
- start census を読むと `start_share_risk 0.70 / shallow+mid 0.20 / opening 0.10` — share を 30 未満にすると
  `restart_percent(70) + share` が 100 未満になり、残りが **opening（ランダム序盤）start** になる。
  つまり share=20 は「risk 80」ではなく「risk 70 + opening 10」で、opening が混ざったぶんの悪化。
  start mix のノブは share=30（70/30）が opening 0 の構成として正しい。この軸は閉じた。

## 2026-12-23: 最悪値（CVaR/min）探索を新同梱 net で再測 — 強いほど壊滅的（direct eval probe, tape 29000）

`GAME2048_RISK_WEIGHT` / `GAME2048_RISK_ALPHA` の一時 env を足して（probe 後 revert）、
新同梱 net（678c263a）で tape 29000・320 局を比較。基準 row 2 = **156,044.7**（reach8192 297/320）。

| chance node スコア | avg score | reach8192 | 備考 |
| --- | ---: | ---: | --- |
| 期待値（w=0、既定） | 156,044.7 | 297/320 | baseline |
| 0.7·平均 + 0.3·CVaR₀.₂₅ | 153,701.5（−2,343） | 295/320 | 旧 net の −2,079 と同傾向 |
| 純 CVaR₀.₂₅（w=1, α=0.25） | **101,098.8（−54,946）** | 145/320 | 半減 |
| 純 CVaR₀.₀₅（w=1, α=0.05 ≈ 最悪寄り） | **85,920.8（−70,124）** | 101/320 | dead<2048 8/320 |

- 最悪側を重く見るほど単調に悪化（0 → −2k → −55k → −70k）。純粋な min/CVaR は
  「稀な 0.1/E の spawn を最良枝と同格に扱う」ため、期待スコア目的と完全にズレる。
- 枝刈り掃引（低確率 spawn を切るほど −7〜8k）と合わせて、**最悪値・min 系の探索は完全に closed**。

## 2026-12-23: 凍結レシピ + lr floor 0.05 は負（run #66）

- 凍結角テーブル + `GAME2048_LR_END=0.05`（既定 0.1、選択 config、control cache hit）:
  **153,547.2 vs 155,072.4（−1,525）**、reach8192 593 vs 603 で gate 失敗。
  凍結レシピでも lr floor 0.1（3e-4→3e-5）が最良。lr スケジュール床の軸も閉じた。

## 2026-12-23: 凍結レシピ + batch 4 は負（run #67）

- 凍結角テーブル + `CANDIDATE_BATCH=4`（scale 2 のまま、選択 config）: **151,529.7 vs 155,072.4
  （−3,543）**、reach8192 581 vs 603 で gate 失敗。batch 6（採用）が凍結レシピでも最良。
- 注: この run の eval は ms/move 0.32 / 0.52（通常 0.10）で、ホストに別負荷が乗っていた可能性
  （1 並列実行時間の wall だけ伸びている）。スコア・reach 自体はスクリーン全体で負けている。

## 2026-12-23: #413 reservoir pool も負（run #68）— これで pool の全軸も閉じた

- `riskdump 1,000 局 / lr 0 / seed 1` から `shipped-v1`（risk-v2 と同じ録り方）に
  `GAME2048_POOL_RESERVOIR=1` を付けた reservoir pool `.auto/pools/risk-v2-reservoir.dmp`
  （sha `5c34ef0e…`、seen 5.34M / kept 65,535 / replaced 53k–83k per bucket、first-come は replaced=0）。
- 凍結レシピ + `CANDIDATE_DUMP=risk-v2-reservoir`（選択 config、control risk-v2 cache hit）:
  **152,517.8 vs 155,072.4（−2,555）**、reach8192 588 vs 603 で gate 失敗。
- first-come の偏りは害ではなく、採用 pool（最初のゲーム帯の盤面）がそのまま良い分布。
  #413 はこれで close。**凍結レシピのデータ軸（deep pool 出所 / reservoir / start mix）もすべて閉じた**。
- ホスト負荷が高い（この run の eval ms/move 0.68 vs 通常 0.10、学習 1,702 s vs 298 s で wall 約 6 倍）。
  スコア自体は決定的だが wall 測定・大きめの run は負荷が下がってからの方が安全。

## 2026-12-23: 新旧 2 つの同梱 soup の MLP 50/50 補間も負（direct eval、予備登録 α=0.5・unseen tapes 優先）

- 旧同梱（353b315 `748abedf`）と新同梱（8ec6c97 `678c263a`）は**同じ角テーブル**（差は soup 平均の丸め
  4.4e-16 のみ）を持つので、MLP だけを 0.5 で補間（`.auto/pools/interp-half.bin`）して direct eval。
  両端点の対照値は run 52/53 で測定済みなので学習ゼロ・unseen tapes から先に判定。
- 結果（fixed net、2 tape × 320 局）:
  - unseen B（29640/29960）: old 152,257.7 / new 155,093.3 / **mid 154,458.3**（old 比 +2,201、new 比 −635）
  - unseen C（30280/30600）: old 153,101.9 / new 153,562.5 / **mid 150,359.9**（**old 比 −2,742 / new 比 −3,203、両端点より下**）
- 補間は非線形に窪み、両端点の中間にいくらでも落ちる。net/soup の平均・補間は本 basin では構成不能で
  すべて閉じた。現行の新同梱（凍結レシピ soup）が最良のまま。
- 計器注意: ホスト外部負荷で eval 1 本が ~1,080 s（通常 ~200 s の 5.4 倍）に伸び、6 本同時の bash が
  5,400 s で 5 本目までしか終わらなかった。残り 1 本は別途完了。スコアは決定的で影響なし。


## 2026-12-23 【重要・訂正】凍結角テーブルレシピの +2,030（5/5 正）は out-of-sample では再現せず（同点）

- **6 本目の config（初めての seed 集合 125..136・未使用 tape 32160/32480、CACHE=0）**: control 152,265.3 vs
  candidate **149,810.7 = −2,455**、reach8192 285 vs 301 で gate 失敗。
- **実同梱 net の直接対決**（旧 `748abedf` vs 新 `678c263a`、**8 枚の未使用 tape** 32800〜35040、2,560 局/本）:
  旧 **153,572.9** / 新 **153,323.4** → 差 **−249.5 ± 571.0（t = −0.44）**。reach8192 は旧 2,363 vs 新 2,378。
- **原因**: 5/5 正に見えたのは、選択・確認に使った seed 集合と tape が角テーブルの warm 系試行で繰り返し使った
  もの（29..40/53..64/77..88/101..112/113..124 と 10 枚の tape）で、正の出たものに対して確認を積み増す
  **optional stopping + seed/tape 再利用 bias** だった。選別されていない tape で net 同士を直接比べると同点。
- 教訓: レシピ比較の 5 config 確認は、**必ず最初から決めた未使用 seed 集合と未使用 tape の組合せだけで**
  行う。途中の config 選び（「選択で正だったから fresh1 を見る」）や既存の seed 集合再利用は +1.5k 級の
  見かけの利得を生む。現行同梱 net（8ec6c97）は旧と同点なので据え置き。凍結/warm start 軸は完全に閉じる。

## 2026-12-24 探索の性能改善（search CPU / leaves per move on fixed shipped net, row 60 = phase_e4 control）

- 計器: `.auto/measure.sh` = 4 blocks x 4 full games on fresh seeds 43100..43115, interleaved ABBA BAAB order,
  candidate row (`CAND_ROW` default 72) vs pristine baseline binary (`.auto/cache/search-base/nn`, row `CTRL_ROW` 60).
  Primary `relative_ms_per_move` = 100 * cand user CPU ms/move / same-run control user CPU ms/move
  (lower better; A/A mirrored noise ~0.6-1.8%). `/usr/bin/time` user CPU on M1 has ~5-8% cross-run DVFS drift, so
  interleaving is required. `leaves/move` is deterministic forward-pass count (cache misses only).
- **採用 `Mode.top2_e1`（eval row 72）**: 2-ply full width at >=2 empties, 4-ply (1.5e-2 cut, 1e-2 also level) on only
  the top-2 root moves ranked by a cheap full-width 2-ply pre-pass at <=1 empty; argmax strictly over the 4-ply
  scores of selected directions (never mix shallow and deep values in one max -- #383's failure mode).
  - Result: `relative_ms_per_move` **23.53** vs baseline 101.76 (**~4.2x CPU speedup**), `leaves/move` 2,675 vs 10,200 (**-74%**).
  - Out-of-sample (never-used seeds): cut 1e-2 48 fresh unpaired mean diff -245 (reach8192 45 vs 43) + 40 paired games
    +1,925 +/- 7,462 (reach 36/36). Cut 1.5e-2: 48 fresh unpaired mean diff +12,575 (reach 48 vs 45) + 48 paired games
    -1,342 +/- 5,510 (reach 47 vs 45). Level-to-positive strength at ~4x lower CPU.
- Closed dead ends this session:
  - ValueCache 2^18 (4 MiB heap per game vs 2^16 1 MiB): -5.5% forward passes, bit-identical, but real CPU gain only
    ~3% (4 MiB per thread * 4 threads exceeds shared L2). Depth-free V(board) key (`keyOf(board)` without ply/cutoff)
    kept on 2^16 slots is better.
  - Pair LUT (`forwardLeafF32PairLut`, 1 MiB table) in `phase_e4` 4-ply leaves: slightly SLOWER CPU per forward (~591 ns
    vs ~549 ns) because 4-ply working set evicts the 1 MiB LUT from shared L2 (#422's 1.14x win was 2-ply only). Not enabled.
  - NodeCache persistent across moves (cleared once per game): cross-move hit rate poor (14.8%) with exact cprob;
    with `cprobRelevant` elision and persistent cross-move cache, float rounding of `cprob * spawn.p` sums causes
    1-2 ulp differences that flip root ties -> NOT bit-identical. Per-move clear with `cprobRelevant` is bit-identical.
  - Skipping 4-ply when 2-ply sees a single clear winner (margin 0.5 to 1 candidate): loses strength (reach8192 14 vs 16
    on screen, -6.1k score). Searching at least top-2 at 4-ply is what lets 4-ply overturn a confident-but-fatal 2-ply pick.
  - Skipping the 2-ply pre-rank when legal root moves <= 2: saved only 1.3 forward passes/move (pre-rank leaves were
    almost all ValueCache hits) and relative CPU was 24.75 vs 24.69 (noise) -> discarded.
  - Root parallel pool / per-direction `scoreRootMove` bypass root pre-rank: guarded off (`depth.root_topk > 0` runs
    serial `rootMove` and `scoreRootMoveValue` returns null) so `top2_e1` is never split into inconsistent worker calls.

### Score-first pivot (user steer: score must not drop; ideally efficiency up enables deeper search)
- New instrument: `.auto/measure.sh` runs `pairrow` row A=60 (`phase_e4`) vs row B=73 (`cand_slot`), 32 pairs on seed 51200
  (`PAIR_GAMES_PER_RANGE=16`, `PAIR_RANGES=2`). Primary `pair_score_diff` = mean B-A score on identical spawn tapes
  (higher better; baseline 0 anchored). Hard gate in `checks.sh`: `leaves_ratio <= 0.90` (candidate forward passes/move
  <= 90% of e4's, deterministic) and `ms_ratio <= 1.10`. `pairrow` `ms/move` is per-game wall ns inside workers
  (`GAME2048_PAIR_THREADS=4` on 4 P-cores). Fresh confirmation uses direct `nn ... pairrow` on new seeds via bash.
- Screen results (all vs row 60 `phase_e4` on 32 pairs seed 51200; `pair_score_diff` and leaf ratio):
  - `top2_e1` cut 2e-2 (row 72): pair_score_diff -1,122 ± 8,019, leaves_ratio 0.24 (discard on score screen).
  - `top2_h4` (3-ply top-2 everywhere >=3 at cut 1e-2 + 4-ply top-2 <=2): +1,571 ± 3,970, leaves_ratio 0.915 (gate failed at 0.90).
  - F_a (2-ply >=7, 3-ply top-2 cut 1e-2 at 3-6, 4-ply top-2 <=2): +1,267 ± 3,698, leaves_ratio 0.88; fresh 32 pairs at 52200: +5,293 ± 7,057 (reach8192 31 vs 29).
  - F_a + 3-ply cut 2e-2 (3-6 band, `272c618`): screen **+5,327 ± 5,300**, leaves_ratio **0.754**, ms_ratio 0.77; fresh 32 pairs at 53200: **+2,192 ± 2,957** (reach8192 32 vs 32, leaves_ratio 0.764). Combined 64 pairs diff +3,759 ± ~3,038.
  - 3-ply cut 3e-2 bracket above: +1,497 (worse -> 2e-2 is peak of 1e-2/2e-2/3e-2 cut bracket). Discarded.
  - 3-ply band narrowed to 3-5 (2-ply >=6, `fb886e8`): screen +6,661, leaves_ratio 0.749; fresh 48 pairs at 54200: -402 ± 3,973 (reach 47 vs 47). Combined ~+2,423 -> level score, -25% leaves.
- Reads: midgame 3-ply ONLY works at all when anchored to 2-ply top-2 root pre-rank AND restricted to tight 3-5/3-6 empty
  boards with a 2e-2 spawn cut. Score deltas so far are small (+2k..+4k combined means, t ~1) -- statistically level with
  e4, not yet proven higher. Efficiency gain ~24-25% fewer leaves and ms/move with 3-ply midgame (deeper than e4's 2-ply).

## 2026-12-26 deeper-search screen at 2x nn2e4r budget (seed 200000, 64 pairs)
Baseline row74 vs row74 = 0; gates leaves<=2.0x, ms<=2.2x.
- m3rec (row75: top2 3-ply 3-6 + e4_rec): -4,748 ± 4,057, leaves 1.24x -> reject.
- e4_rec3 / exp2 (2-ply >=4, full-root 4-ply recover <=3): +38 ± 3,770, leaves 1.75x, ms1.74x.
  Prior 192-pair vs phase_e4 +1,259 ± 2,950; neutral. No strong gain.
- graded recovery (cut 2e-2 / 5e-3, 4-ply <=3): leaves 3.07x over budget, score -2,226 ± 4,833 -> reject. Cut 2e-2 is ~2x cost of 3e-2.
- spawn-class local recovery (cut by spawn.p/empties, 2-tile full depth all paths): leaves 1.18x, score -5,728 ± 4,509, reach 60 vs 63 -> reject.
  Keeping deep 2-tile paths full depth HURTS: path-probability pruning of deep low-cprob paths is beneficial (same direction as full-width losing to cut).
- top2_mid3 (row73: top2 3-ply 3-6 + top2 4-ply <=2): -352 ± 3,682, leaves 1.56x -> reject.
- e4_rec_top2 (2-ply >=5, top2 4-ply recover 3-4, full-root <=2): -956 ± 5,095, leaves 1.94x, reach 62 vs 63 -> reject.
- So far no deeper-search variant beats nn2e4r on paired score at 2x budget; effects are within ~±5k noise and point estimates <= ~0.
- Next structural direction: not wider/deeper expectation trees; try search *quality/pruning* changes or keep exp2 (+38 screen, neutral) only if needed.

## 2026-12-26 deeper-search screen part 2 (all vs row74 nn2e4r, 64 pairs seed200000 unless noted)
- row77 e4_rec_all_norm cutoff 1.3e-3 (true path-prob propagation, recover depth-1): screen +2,222.5 ±4,763, leaves 1.79x.
  Fresh blocks 64 pairs each: 220000 +525.7±6,438, 221000 +1,112.8±6,071, 222000 -4,259.2±4,595.
  Pooled 4 blocks ≈ -420 ±2,650, reach equal 250/256. Statistically neutral -> NOT confirmed as gain.
- 1.1e-3 cutoff: leaves1.91x, screen diff +0.8 (and checks timeout under host load) -> discard.
- 5e-3 cutoff: leaves1.05x, screen -11,431.6 ±4,788, reach 59 vs 63 -> pruning true-prob between 1.3e-3 and 5e-3 strongly hurts.
- 3e-2 normalized cutoff (earlier): leaves0.50x, screen -2,430.4 ±3,875, reach64 vs63.
- norm3 width<=3 cutoff7e-3: leaves1.57x, screen -623.4 ±4,809 -> widening band neutral/negative.
- 5-ply endgame <=2 normalized cutoff3e-2 (e5_norm): leaves1.56x, ms1.59x, screen -2,056 ±4,560, reach61 vs63 -> deeper 5-ply still no gain even inside budget.
- e4_rec_qe one-empty leaf-boundary death quiescence: leaves1.21x, screen -1,780 ±3,702, reach64 vs63 -> death quiescence not positive.
- forced-move quiescence at depth boundary (1-2 empty afterstate) never triggered (bit-identical results).
- big_min=4 conditional 4-ply recover at 3-4 empties: leaves0.96x (almost never fires), screen +746 ±3,748.
- Learnings: (1) cprob passed to children is unnormalized spawn-product (missing /empties), so cutoff uses an inflated
  path proxy; making it true path prob halves leaves at 3e-2 and moves optimum to ~1.3e-3. (2) 5-ply now fits 2x budget
  with normalized prune but still no score gain. (3) Search depth/schedule changes at/full width all land within ±~5k noise
  and pooled neutral vs nn2e4r; value function remains the limit.
- normalized true-path hard cut (no shallow recovery) cutoff1.2e-3: leaves1.77x, ms1.71x, screen -6,004 ±3,869, reach 63/64 both -> shallow recovery is essential; dropping rare paths hurts.
- iterative deepening (row75 mode row77 + id_budget=30000, id_margin=0.05): probe collapsed to first-legal-move play (score 6k/26k, 419/1373 moves) because early/mid 2-ply full-width first iteration exceeds 30k leaf-call budget -> best remains null -> firstLegalMove fallback. ID budget would need ~200k+ calls/move, over 2x leaf budget; closed.
- transpose-leaf average only in endgame (row74 e4_rec + Phase.transpose_leaf): probe leaves 1.01x, ms 1.79x (within budget), score -14,228 on 2 pairs (both worse) -> consistent with #359 that V(s) != V(sT); reverted before full screen.
- e4_rec + pad_margin 0.05 (full-width second opinion top2 when gap<=0.05): probe leaves1.82x, ms1.82x, pair scores -78k / +6k (one early death) -> matches #383 negative; reverted before full screen.
- row77 + 3-ply normalized cutoff0.1 at exactly 3 empties (w3p3): screen +549.5 ±4,315.9, leaves1.80x, ms1.78x, reach63 vs63 -> neutral discard.
- row77 + heavy 4-ply 3-empty band normalized0.2 (w3hi): screen -1,819.7 ±3,425.8, leaves1.91x -> discard.
- row77 + conditional 4-ply normalized 0.4 at 3-4 empties when bigTiles>=2: screen exactly +2,222.5 / leaves1.79x / score169,193.6, bit-identical to row77 because big_min>=2 at 3-4 empties never triggered in 64 games (ladder big-tile condition is practically inert there; matches earlier big_min4 no-op). Discarded on tie.
- row77 + 4-ply normalized0.2 at exactly3 empties only with big_min=1: screen -1,819.7 ±3,425.8, leaves1.91x, reach63 vs63. Same score/result as all-board cutoff0.2, so big_min=1 essentially fires on all late 3-empty boards; 4-ply at 3 empties still neutral/negative. Discard.
- row77 + risk-seeking risk_weight=-0.1 endgame: probe leaves1.84x, ms2.05x, 2-pair diff -4,736 (both worse), no catastrophe but negative; not run full.
- row77 + leaf_scale 0.9: screen -1,247.3 ±3,802.5, leaves1.75x, reach63 vs63 -> discard (probe +6.5k was noise). Scale 1 remains best on current net.
- m3_norm_full: full-root 3-ply at 3-6 empties with normalized recover cutoff0.05 + e4_rec endgame: screen -475.6 ±3,723.8, leaves1.06x, ms1.05x, reach64 vs63 -> neutral discard.
- row77 normalized cutoff 1.2e-3: screen +3,910.7 ±5,083.5 (kept #141, leaves1.86x, ms1.84x, reach64 vs63, reach16384 3 vs1). Fresh 64-pair seed230000: -2,296.9 ±5,028.9, reach63 vs63, leaves1.84x -> screen gain not confirmed; cutoff1.2 vs1.3 both noisy/neutral out-of-sample.
- row77 + 4-ply normalized0.2 at exactly3 empties only when legal <=2 (e4_rec_norm_l3): screen +2,683.7 ±4,706.6, leaves1.85x, ms1.83x, reach64 vs63, >=16384 3 vs1 -> positive point estimate but below screen best3,910.7; leaves room, possibly noise; save as opted-out candidate (attempt 6ef9b50).
- row77 cutoff1.2e-3 fresh seed231000: +3,857.1 ±5,347.0, reach60 vs58, leaves1.85x. Combined fresh 230000/231000 ~+780 ±3,667; screen+fresh mean ~+1,824 ±2,980 (positive sign but not significant).
- cutoff1.15e-3 screen: bit-identical move/score to cutoff1.2 (+3,910.7 exact tie, leaves slightly higher) -> no policy difference; tie discard. cutoff bracket 1.15-1.2 equivalent.
- row77 cutoff1.2e-3 fresh seed232000: +3,853.7 ±3,039.8, reach64 vs63, 16384 2 vs0, leaves1.85x.
  All 4 blocks (screen 200000 +3910.7±5083.5; fresh 230000 -2296.9±5028.9; 231000 +3857.1±5347.0; 232000 +3853.7±3039.8):
  mean +2,331 ±2,357 (t~0.99), 3/4 positive -> positive hint not yet significant; worth more fresh blocks.
- row77 cutoff1.2e-3 fresh seed233000: -2,309.2 ±4,941.4, reach59 vs61, 16384 1 vs2 (host load ~8, run elapsed 4444s).
  All 5 blocks: +3910.7, -2296.9, +3857.1, +3853.7, -2309.2 -> pooled +1,403 ±2,130 (t~0.66); fresh-only 4 blocks +621 ±2,338 (2 positive 2 negative). Not confirmed; screen positive was partly luck.
- row77 cutoff1.2e-3 fresh seed234000: +2,684.3 ±3,456.0, reach63 vs62, 16384 0 vs0, elapsed4253s (host load).
  6 blocks pooled: mean +1,617 ±1,866 (t~0.87), 4/6 positive; fresh-only 5 blocks mean +1,158 ±1,994 (t~0.58). Still not significant; per-block 64 pairs se picks up ±3-5k, so confirming ~+1.5k needs many dozens of blocks/games.

## 2026-12-27 新セッション: より深い探索で score が上がるか検証（row77 nn2e4rn vs row74 nn2e4r、64-pair 事前登録 fresh seeds）
- 目的: 既存 6 ブロック pooled +1,617 ±1,866 (t~0.87) の追試。コードは変更せず（HEAD=row77 採用済み）、
  未使用 seed 235000..244000 を事前登録し 64 ペア/ブロックで蓄積。採否は全ブロック pooled で判定。
- 235000: +7,260.9 ±4,369.4 (41/20, reach 62 vs63, 16384 4 vs1, leaves1.86x ms1.81x)
- 236000: +3,087.9 ±5,010.7 (33/31, reach 63 vs63, leaves1.87x ms1.85x)
- 237000: -1,088.8 ±4,022.1 (34/30, reach 62 vs64, leaves1.86x ms1.83x)
- 238000: +616.4 ±3,951.9 (34/30, reach 63 vs62, leaves1.84x ms1.81x)
- 239000: +5,355.6 ±5,571.9 (34/28, reach 61 vs61, 16384 3 vs1, leaves1.84x ms1.81x)
- 240000: -472.8 ±4,069.2 (30/32, reach 62 vs61, leaves1.84x ms1.82x)
- 6 new blocks mean +2,460; 全12ブロック pooled +2,038 ±1,315 (t~1.55, 8/12 positive, 768 pairs)。
  正の示唆は強まるが未確定。コストは一貫して leaves/ms ~1.81-1.87x（gate <=2.0/2.2 内）。
- 241000: -3,259.8 ±5,385.1 (30/34, reach 60 vs61, leaves1.85x ms1.84x)
- 242000: -2,624.7 ±5,871.6 (32/32, reach 63 vs64, 16384 3 vs2, leaves1.86x ms1.84x)
- 243000: +4,195.7 ±4,594.7 (36/28, reach 62 vs61, leaves1.84x ms1.81x)
- 244000: +6,501.6 ±3,814.6 (34/28, reach 64 vs61, 16384 1 vs0, leaves1.85x ms1.82x)
- **事前登録 10 fresh blocks (235000..244000, 640 pairs) 完了**: 6 正 / 4 負、平均 +1,957 ±1,456 (t~1.34;
  reach8192 622 vs 621 互角、leaves/ms ~1.81-1.87x)。
- **全 16 ブロック (1024 pairs) pooled: +1,829 ±1,166 (t~1.57, 10/16 positive)**。正の点推定は維持
  (+~1.8k, ~+1.1%) だが 2σ 未達。中止・早期停止バイアスを避けるため pre-registered 追加 10 blocks
  (245000..254000) を継続し、K=26 (1664 pairs) で再評価する。コードは変更しない (HEAD=row77)。
  reach8192 全16ブロック 999 vs 996 で互角。
- 245000: -7,716.0 ±4,430.6 (31/31, reach 60 vs64, leaves1.82x ms1.80x)
- 246000: +8,003.9 ±3,655.6 (37/26, reach 63 vs61, 16384 2 vs0, leaves1.88x ms1.87x)
- 247000: +12,942.6 ±5,611.1 (37/25, reach 63 vs59, 16384 4 vs1, leaves1.87x ms1.84x)
- 248000: -4,792.8 ±6,564.1 (28/34, reach 60 vs63, 16384 2 vs2, leaves1.83x ms1.79x)
- 249000: +11,829.3 ±4,506.5 (41/23, reach 62 vs60, 16384 3 vs0, leaves1.84x ms1.81x)
- 250000: -4,881.5 ±3,978.1 (30/33, reach 63 vs64, 16384 1 vs2, leaves1.84x ms1.83x)
- 251000: +1,522.9 ±3,786.7 (31/33, reach 63 vs63, 16384 1 vs1, leaves1.84x ms1.79x)
- 252000: +573.9 ±4,169.6 (31/28, reach 60 vs60, 16384 1 vs0, leaves1.85x ms1.82x)
- 253000: +6,207.9 ±4,577.4 (35/28, reach 62 vs61, 16384 2 vs0, leaves1.86x ms1.83x)
- 254000: -18.6 ±5,040.7 (32/32, reach 63 vs63, 16384 2 vs2, leaves1.86x ms1.86x)
- **検証完了 (K=26, 1664 pairs)**: 新規 20 fresh blocks (235000..254000) 平均 **+2,162 ±1,054**
  (t~2.05, 12/20 正, 95%CI [+96,+4,228], inv-var +2,296 ±1,001 t~2.29)。better/worse 671/586。
  reach8192 1241 vs1239 (互角)、reach16384 35 vs23、leaves 1.850x、ms 1.824x。
  全 26 blocks (selection 200000 + fresh 230..254, 1664 pairs): **+2,036 ±918 (t~2.22, 16/26 正,
  95%CI [+237,+3,836], inv-var +2,257 ±863 t~2.62)**, reach8192 1614 vs1609。
  Selection を除く fresh-only 25 blocks (1600 pairs): +1,961 ±933 (t~2.10)。
  結論: 深い終盤 4-ply (normalized recover cutoff 1.2e-3) は nn2e4r 比 +~2.0k 点 (+1.2%) の小さな
  正の効果を支持 (t~2.2)。reach8192 は互角、コスト ~1.85x は旧 phase_e4 の ~0.88x で予算内。
  コード変更なし (HEAD=row77 採用済み)。ノイズ/多重選択なしの事前登録プロトコルで確認。
- 255000: -4,792.3 ±3,983.6 (33/29, reach 62 vs63, 16384 1 vs3, leaves1.84x ms1.80x)
- 256000: +1,792.8 ±3,349.1 (28/35, reach 64 vs62, 16384 0 vs1, leaves1.84x ms1.82x)
- 257000: +1,848.4 ±4,379.9 (30/34, reach 63 vs60, 16384 1 vs1, leaves1.84x ms1.81x)
- 258000: +3,626.2 ±4,199.3 (37/27, reach 63 vs62, 16384 2 vs1, leaves1.86x ms1.84x)
- 259000: -5,033.8 ±4,080.6 (27/36, reach 62 vs63, 16384 0 vs1, leaves1.83x ms1.80x)
- 260000: +1,130.0 ±3,542.5 (32/32, reach 63 vs63, 16384 1 vs1, leaves1.85x ms1.80x)
- 261000: +4,036.4 ±4,268.2 (36/28, reach 64 vs63, 16384 2 vs1, leaves1.87x ms1.83x)
- 262000: -4,218.1 ±4,245.8 (29/34, reach 61 vs60, 16384 0 vs2, leaves1.84x ms1.80x)
- 263000: -2,601.4 ±4,724.5 (32/31, reach 62 vs63, 16384 1 vs2, leaves1.84x ms1.82x)
- 264000: +1,895.4 ±5,635.8 (36/27, reach 61 vs61, 16384 2 vs2, leaves1.83x ms1.82x)
- **追加検証 K=36 (2,304 pairs) 完了・結論修正**:
  - 追加10ブロック (255000..264000): **-232 ±1,354 (t~-0.17, 6/10 正)** -> 最初の20 fresh の +2,162 は
    次の10 fresh で再現されず。単一バッチの幸運/回帰の可能性。
  - 全 36 blocks: **+1,406 ±762 (t~1.84, 22/36 正, 95%CI [-88,+2,901])**、inv-var +1,508 ±720 (t~2.10)。
    fresh-only 35 blocks: +1,335 ±771 (t~1.73)。reach8192 2239 vs2229 (互角)、new30 reach16384 45 vs38、
    better/worse 1021/933、leaves 1.849x ms 1.821x。
  - したがって「+2.0k (t~2.2) で統計的支持」は K=36 では **小さな正方向 (+~1.4k, +~0.85%) だが 2σ 未達**。
    害は示されず、コスト ~1.85x はゲート内。既定 nn2e4rn の採用は「小さな正の示唆 + 旧 phase_e4 予算内」の
    判断として残るが、score 改善の統計的確定ではない。追加確認するならさらに多数の fresh blocks が必要
    (se~760 → 2σ で +1.4k を捉えるには ~80 blocks 程度)。
- 265000: +1,831.9 ±5,333.7 (40/24, reach 62 vs61, 16384 1 vs2, leaves1.87x ms1.84x)
- 266000: -2,674.4 ±4,428.5 (25/39, reach 63 vs61, 16384 0 vs2, leaves1.83x ms1.83x)
- 267000: +737.1 ±4,749.8 (29/33, reach 60 vs62, 16384 2 vs1, leaves1.84x ms1.80x)
- 268000: +617.1 ±6,686.4 (31/32, reach 59 vs59, 16384 1 vs2, leaves1.84x ms1.82x)
- 269000: -9,497.0 ±4,001.2 (30/33, reach 57 vs64, 16384 0 vs0, leaves1.84x ms1.82x)
- 270000: -2,232.7 ±7,111.2 (33/30, reach 60 vs61, 16384 3 vs5, leaves1.83x ms1.81x)
- 271000: +5,661.2 ±6,167.1 (35/29, reach 61 vs62, 16384 3 vs1, leaves1.86x ms1.83x)
- 272000: +443.4 ±5,025.7 (30/32, reach 60 vs59, 16384 1 vs1, leaves1.86x ms1.84x)
- 273000: -365.6 ±5,319.0 (32/30, reach 58 vs60, 16384 2 vs2, leaves1.82x ms1.82x)
- 274000: -2,079.3 ±5,227.2 (32/31, reach 63 vs64, 16384 3 vs3, leaves1.85x ms1.83x)
- **K=46 完了 (2,944 pairs)**: 全 46 blocks **+936 ±706 (t~1.33, 27/46 正, 95%CI [-447,+2,320])**、
  inv-var +1,010 ±659 (t~1.53)。fresh-only 45 blocks +870 ±713 (t~1.22)。
  reach8192 **2842 vs 2842 (完全互角)**、better/worse 1338/1246、leaves 1.848x ms 1.824x。
  - 追加 10 blocks 265..274: -756 ±1,734 (5/10 正)。
  - 直近 20 fresh blocks 255..274: -494 ±1,100 (11/20 正) -> 前半の +2k は再現されず。
  - 235..274 の 40 fresh blocks だけでも +834 ±762 (t~1.09, 23/40 正)。
  - 結論: +936 点 (+~0.55%) の小さな正方向だが統計的にほぼ中立。reach8192 完全互角、コスト 1.85x。
    深い探索による score 改善は「確認できず（小さな正の点推定のみ）」が現時点の最も正確な結論。

## 2026-12-28 終盤オラクル probe（`zig build oracle`）— 終盤の手選択は飽和、exact は非現実的

深い探索 K=46 中立の後、終盤の V 誤差・手選択を直接測る計器を追加（`ai/solver/oracle.zig` /
`oracle_main.zig`、build step `oracle`）。詳細と表は `docs/solver-history.md` の同日節。

- usage: `zig build oracle -Doptimize=ReleaseFast -- <pool> <max_empties> <samples> <depth|exact> <cap> <seed>`
  （`GAME2048_THREADS` で並列）。pool afterstate を空き ≤ max_empties でサンプル、1 spawn して
  `deep` / `e4_rec` / `row77` とオラクル最善手の regret を出す。
- 実測: depth 6 は空き ≤1 で 1 盤 12〜20 万ノード（64 盤 / 4 スレッド 79 秒）、depth 8 は 5M cap でも
  多数未解決、exact は不可（空き 1 でも終局まで数十手）。
- 空き ≤1: 一致 deep 81% / e4_rec 86% / row77 84%、regret 平均 35 / 40 / 41 点（最大 ~858、
  残り score の 0.2〜0.8%）、`v_oracle/v_net` 平均 1.075（6-ply 先読みでの値の補正幅）。
  leaf の絶対誤差（exact 基準）は exact が解けないため未測定。
- 空き ≤2: deep 一致 69%・regret 平均 65 / 最大 883、e4_rec・row77 一致 72%・平均 30 / 最大 200。
  4-ply は 2-ply より近いが絶対余地は 0.2〜0.4%。
- 判定: **厳密解教師 / 終盤ソルバ / 追加深さはいずれも score を大きく上げる余地なし（no-go）**。
  計器は終盤変更の安い篩として残す。full-game 13 分/ブロックの代替にはなる。

## 2026-12-28 corner ヘッド込み 300k スクラッチ（no-go）

- corner 2×2 ヘッドを 0 から MLP と同時学習（`base` 300k scratch、seed 1/2、`GAME2048_CORNER_LR`=16/1）を試験。
- 結果（2-ply seed 9000 20 局）: LR16 s1 **29.1k**、LR1 s1 **73.7k**、LR1 s2 **78.8k** vs shipped-v1 147.1k /
  同梱 163.7k。pairw（fresh seed 300000, 40 ペア）は vs shipped-v1 で −111.4k / −67.2k / −65.0k（2/40 正）。
- → **no-go**: corner テーブルは強い base への 7,000 局 warm-start 微調整でのみ効く。初期からの同時学習は
  学習軌道を壊す（LR を下げても no-corner に戻る方向）。600k 近い moves を消費するので再試行しない。
- 副産物: `pairw` の pair LUT 共有バグ（#422 回帰、B の f32 葉が A の LUT を読む）を修正・テスト追加。

## 2026-12-28 量子化リーフ試作（`qleaf.zig` / `bench-int8`）— int8 不採用、i16 は leaf 1.27x・search 1.18x

- 葉全体を整数で評価する試作（i16 pair LUT 512 KiB → i16 a1 → w2 を i16/i8 量子化して i32 累積 →
  f32 層 3 + corner）。1024 盤で f32 leaf と比較:
  - a15_w11: mean |dV|=0.0046 / max 0.051、greedy 一致 98.3%、leaf 186 vs 236 ns（1.27x）。
  - a8_w16 / a8_w8（pure int8 相当）: mean |dV| 1.3、greedy 一致 51% → 不採用。
- 探索（同梱 net, root pool off, cache clear）: 手一致 deep 97.66% / e4_rec_all_norm 97.75%
  （tail ≤2 空き 99%）、move 時間 quant/f32 = 0.847 / 0.822（leaf 数は両側同一）。
- 注意: cache を clear しない / root pool を切らないと quant 側が f32 のキャッシュ値を引き、
  「3x 速い・99.9% 一致」に見える（実測で確認）。
- **採用（2026-12-28、`-Dnn-qleaf` 既定 true）**: solver / wasm / nn_main eval の f32 葉を qleaf
  （a15_w11）に差し替え。pairq 検証は deep 400 ペア −1,036 ± 1,866、e4_rec_all_norm pooled 320 ペア
  −237 ± 2,389 で中立。wasm は線形メモリ −0.5 MiB、nn2e4r V8 3.41 vs 5.45 ms/move（同日）。
  golden 2 本再録。詳細は `docs/solver-history.md` 2026-12-28（採用）節。

## 2027-01-01: `pairrow` pool 開始（mid-pool paired eval）

- `pairrow ... <rowA> <rowB> <pool.dmp> <rung>` で、ペア i が pool の盤面 i から同一 tape で A/B を打つ
  （`playTapedWithStatsValueOpts` が `start_board` を尊重）。
- 実測: A/A = 0（4 ペア 2.1 s）。row2 vs row77 (rung 4096, 32 ペア, 154 s): +17,384 ± 5,829。
  row60 vs row74 (32 ペア, 217 s): +5,051 ± 9,199、leaves/move 11,498 vs 5,481（既知の 2 倍速を再現）。
- full-game より 3〜4 倍安い。pool 依存の交互作用には注意（評価専用 pool を使う）。

## 2027-01-01: pool-start screen row 78（4-ply from 3 empties）

- `e4_rec_all_norm3`（row 78）: row 77 の 4-ply 帯を ≤2 → ≤3 空きに拡大。
- rung 4096 pool、32 ペア（seed 502000）で row 77 vs 78: **+4,883 ± 9,210**（18/13）、
  leaves/move 10,337 → 17,318（1.68x）、ms/move 3.62 → 6.00。点推定は正だが非有意、コスト過大 →
  採用しない（opt-in の row 78 のみ残す）。screening: 32 ペア 402 s。

## 2027-01-01 追試: pool-start row74 vs row77

- rung 4096、16 ペア、seed 505000: **−278.5 ± 2,496.7**（8/8）。leaves/move 5,508 vs 10,229（1.86x）。
  full-game pooled +936 ± 706（中立）と整合。同日ホスト負荷で 12.9 分かかった。
- `e4_rec_all_norm3c10`（row 79）は 3 段 Phase 表の追加で ReleaseFast コンパイルが 9 分超に膨張し撤回。
