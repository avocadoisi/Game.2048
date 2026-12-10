# run 待ちキュー

CPU を使う検証・学習・計測は **1 本ずつ**回す（`.pi/skills/tdd-2048/SKILL.md` の「Parallel implementation, serial
measurement」、`docs/measurement.md`）。コード修正は worktree で並列に進め、ここに積んだ run は順番に回す。
issue 側は `train:wait` を付け、待ちの理由（順番待ち）をコメントに残す（`docs/issues.md`）。

## ルール

- 1 本ずつ。並列にしない（wall と ms/move が意味を失う）。始める前に `uptime` で負荷を見る。
- 学習は 4 時間上限、候補 1 件につき学習 2 回・最終評価 1 セット（#336、`docs/measurement.md`）。
- 回したら採否と数値を issue に残し、`train:wait` を外す（close するなら先に外す）。
- 前提のコードが merge するまで回さない。前提が崩れたらこの表を直す。

## 2026-12-07 に閉じた（run 済み）

| issue | 結果 | commit |
| --- | --- | --- |
| #454 | 連鎖評価の較正: `P(8192)` 予測 93.5% / 実測 92.5%（比 1.01）、`P(16384)` 1.2% / 1.2%（0.94）、score 0.973 | `cb25d1c` |
| #443 | wasm 2m00s + smoke OK（3 方針 nn2/nn3/nn3e、reach ladder の形式検査込み） | — |
| #448 | `zig build test` 9m28s（478 本）/ `test-slow` 2m51s（57 本）/ `gate.sh all` 9m29s。CI 90 分に余裕 75 分 | `55bc6dd` |
| #456 | golden は `gate.sh all` の `zig build test` で緑 | — |
| #453 | `record-bench.sh` 削除済み、`gate.sh all` 緑 | — |
| #452 | `nn 200` が exit 1 で拒否、明示パスは通る、同梱 net 無変更 | — |
| #450 | `base` + `train_seed=2` と `riskmix` + `replay_k=50` がどちらも exit 1 で拒否 | — |
| #451 | `/tmp/nn_avg.py` 退避で 3 seed screen 完走（17m02s、`training_stints_control=3`） | — |
| #446 | capacity は定数、`isWasm` 0 件、wasm ビルド緑 | — |
| #458（新） | `test-slow` の root がコンパイルできなかったのを修正（58 → 57 本） | `55bc6dd` |

## 2026-12-08 に閉じた（コードのみ、run 不要）

| issue | 内容 | commit |
| --- | --- | --- |
| #419 | control rung trace を内容鍵で再利用（`cc_lookup` / `CACHE=0` / 鍵の各要素で miss / hit 時に `saved n s`） | `8a2feae` |
| #416 | 実 run が書く pool に素性を記録し、`GAME2048_REQUIRE_POOL_HASH` を `nn_main` で読む（v1 pool は `pool provenance: v1 none` の後に拒否） | `423b760` |
| #414 | start census（`METRIC start_<band>_<tile>_<empties>`、`.auto/checks.sh` の ±2pp 検査、5000 局で risk 70.6% / mid 14.8% / shallow 14.6%、redraw 0） | `8d4998b` |
| #410 | trace に `r2048..r16384`、`stage-stats.py` に moves 行（paired 中央値 + 符号検定 + 打ち切り + 生存列）。fixture で「二値 flat だが moves で差」、実 trace で r4096 中央値 912 | `e214d48` |
| #423 | ペア並列化。1/2/4/8 スレッドで byte 一致、8 ペア 36 s → 8.3 s、`GAME2048_PAIR_LEGACY=1` が旧 main と一致 | PR #468 |

## 1. すぐ回せる（コードは main に入済み）

| issue | 種別 | 回すもの | 前提 |
| --- | --- | --- | --- |
| ~~#454~~ | 検証 | 済（2026-12-07）: `FULL=1 GAMES=80 RANGES=1 SEED=29000` で `P(8192)` 予測 93.5% / 実測 92.5%（比 1.01）、`P(16384)` 1.2% / 1.2%（0.94）、score 149,822 / 153,939（0.973）、3 rung で 95.7 s / フル 80 局 61 s。数値は `docs/measurement.md` の「Chained rungs」節 | 済 |
| #448 | 計測 | (1) `ai/solver/nn_slow_test.zig` の 58 本を 1 本ずつ `zig build test-slow "-Dtest-filter=<正確な test 名>" --summary all` で計時し（filter は compile-time なので 1 本ごとにビルド。名前は `grep -n '^test "' ai/solver/nn_slow_test.zig`）、`run test` 行の wall を `docs/measurement.md` のスループット表に足す。(2) `time zig build test` / `time zig build test-slow` / `time scripts/gate.sh all` を計り、CI（`.github/workflows/gate.yml`）の `timeout-minutes: 90` に収まるか確認 | merge 済み（`6d4d59d`）。`test-slow -Dslow-tests=false` で 58 本全部がコンパイルを通ることを確認、`node --test` 16 本（nn_avg 2 / stage-stats 9 / gate 5）緑。`gate.sh all` は wasm ビルド + node テストを足したので前より重い |
| #443 | 検証 | `zig build wasm -Doptimize=ReleaseFast` + `scripts/wasm-smoke.mjs`（`.reach` の形式検査、nn3e の 5 秒応答） | merge 済み（`a3f992c`）。ladder と smoke 検査は既存、description の出所と docs の記述を直した |

## 2. コード merge 後に回す検証

| issue | 種別 | 回すもの | 前提 |
| --- | --- | --- | --- |
| #452 | 検証 | `docs/measurement.md` の生コマンド 3 本がそのまま通ること: `pairw 30 ai/solver/nn_weights.bin 1 - /tmp/cand.bin`（20 局）、`resume 30 /tmp/cand.bin 1 - - - 0,2`、`base 30 /tmp/cand.bin 1 par`（20k ゲーム） | merge 済み（`9f88a80`）。`test-nn-main` 70/70 と `nn 200` の拒否は確認済み |
| #446 | 検証 | `zig build test`（速いテスト全ターゲット）+ `zig build test-slow`、`zig build wasm -Doptimize=ReleaseFast`、`zig build test-nn "-Dtest-filter=node cache slot" -Dtarget=wasm32-freestanding`（コンパイルと slot テスト） | merge 済み（`5201d8e`）。native の 8 本は緑 |
| #449 | 検証 | 既定レシピ（5,000 局 × seed 2/3/4）の重みが bit-identical か（`ARM=control ./.auto/measure.sh` の成果物 SHA-256）、holdout 150,274.1 / 150,319.2 | 4 ノブ削除の merge |
| #445 | 検証 | 同上（`ft2` と `deep_*` 削除後） | 削除の merge |
| #432 | 検証 | (1) `zig build ranking -Doptimize=ReleaseFast -- 8 5 1000 nn2` を pool ON（修正後）と pool OFF（`nn.zig` の `root_pool_enabled` を一時的に `= false` に変えてビルドし直す）で同じ seed で回し、wall と各 run の score / moves / best_tile が完全一致すること。(2) `zig build ranking -Doptimize=ReleaseFast -- 8 5 1000 nn,nn2` の wall を記録し、README と `docs/measurement.md` の「直列で回している / 8 スレッド x root pool の競合」を実測に置き換える | merge 済み（`ea1ce16`）。`test-nn` の並行 batch テスト 1/1 は確認済み。`ranking` には pool を切る env が無いので OFF 側は 1 行の一時編集が要る |
| #411 | 検証 | (1) `scripts/stage-eval.sh <candidate> [control] [pool]` を実データで回し、各 stage の `n` / `diff` / `p` / `verdict` が変更前と同じ RANGES の数字と一致すること。(2) 片腕だけ `RANGES=4`、もう片腕 `RANGES=8`（同じ pool / seed）で trace を保存し、`python3 scripts/stage-stats.py --target <t> cand.trace ctrl.trace` が非 0 で落ち、`--by index` は数字を返すことを記録 | merge 済み（`fbeec0b`）。`node scripts/stage-stats.test.mjs` 7/7、`test-nn-main` 75/75 は確認済み。**前提**: 各 stage の pool バケットが games 以上の異なる盤面を持つこと（`eval rung: ... distinct_starts=` を確認）。少ないと `starts[i % found]` で同じ盤面が回り、`h` の重複エラーになる |
| #412 | 検証 | `scripts/stage-eval.sh <candidate> ai/solver/nn_weights.bin /tmp/game2048-risk-v2.dmp` の `8192->16384` 行（cand / ctrl / diff / verdict）と、run の stderr に出る `warning: … started at or above target 16384`。pool に 16384 盤面が無ければ deeper pool を録るか合成 pool で 1 回確認 | merge 済み（`45aeb6a`）。`node scripts/stage-stats.test.mjs` 9/9、`test-nn-main` 76/76。`stage-eval.sh` は統計行を `$(...)` で取るので警告は表に出ない。**注意**: target 以上の開始盤面は両腕とも非到達扱いになるため cand / ctrl の率が下がり、`flat` が消えることがある |
| #416 | 検証 | (1) 実 pool での eval: `GAME2048_EVAL_RUNG=4096 GAME2048_EVAL_POOL=/tmp/game2048-risk-v2.dmp zig build nn -Doptimize=ReleaseFast -- 0 40 29960 0 8 riskmix 30 ai/solver/nn_weights.bin 1 - /tmp/game2048-risk-v2.dmp 40 2` で `pool provenance: v1 none` の行を記録。(2) 同じコマンドに `GAME2048_REQUIRE_POOL_HASH=<hex>` を付けて拒否と exit code を記録。(3) `scripts/stage-eval.sh <candidate> [control] [pool]` の最終行に素性が入ること | merge 済み（`713dc93`）。`test-nn` 170/170。**書き手側は未接続**: `dump.recorder` を `nn_main` の dump 保存で設定する 1 行が要る（#444 の merge 後に follow-up）。それまで `/tmp` の pool は v1 のままで、hash を要求すると拒否される（安全側） |
| #424 | 計測 | 160 局 arc で static / dynamic の wall と CPU 時間を比べる。dynamic 腕は `pub var mode: Mode = .static;` を `.dynamic` に変えてビルドし直してから同じコマンドを回し、終わったら戻す（`parallel.zig` からは env を読めない: Zig 0.17 は `std.process.Init` 経由、libc 無し）。`GAME2048_EVAL_RUNG=4096 GAME2048_EVAL_POOL=/tmp/game2048-risk-v2.dmp GAME2048_EVAL_TRACE=1 /usr/bin/time -l zig build nn -Doptimize=ReleaseFast -- 0 20 29960 0 8 riskmix 30 ai/solver/nn_weights.bin 1 - /tmp/game2048-risk-v2.dmp 40 2`。記録: `real` / `user` / `sys`、`nn 2-ply` 行、trace の diff（空のはず）、`stage-stats.py` の verdict。判定: dynamic の wall が改善し CPU 増が同期コストで説明できるなら既定を `.dynamic` に、無ければ `.static` のまま | merge 済み（`ea67c14`）。**既定は `.static` のまま**（issue の「改善がなければ static を維持」）。`test-parallel` 3/3、`test-bench` 7/7 は確認済み。`parallel.map` は `par` 学習・bench・ranking・nn eval 全部が使うので、#445 / #449 の bit-identical 検査が新経路を初めて通す |
| #440 | 検証 | (1) `CACHE=0 ARM=control ./.auto/measure.sh` を 2 回回して成果物と評価行の sha256 が完全一致。(2) `ARM=control ./.auto/measure.sh` の miss → store → hit で同じ数字。(3) 鍵の要素を 1 つ変える（`CONTROL_LR` / `CONTROL_SHARE` / `EVAL_SEEDS` / `DUMP` / `build.zig`）と必ず miss し、理由が 1 行で出る。(4) 連続 3 screen の hit 率と総 wall を `docs/measurement.md` に追記 | merge 済み（`a4f123e`）。`bash -n` / `shellcheck` / `bash .auto/control-cache.sh selftest` は確認済み（合成ファイルのみ）。前提: control が fresh で bit-identical（#488）。hit 時は `training_seconds_control` / `training_moves_control` がキャッシュ側の数字なので、wall の削減はそこに出ない |
| #453 | 検証 | `scripts/gate.sh all` が緑であること（`scripts/record-bench.sh` 削除後。`fast` は確認済み） | merge 済み（`c48d08b`） |
| #456 | 検証 | `zig build test`（速いテスト全ターゲット）+ `zig build test-slow` と `scripts/gate.sh all` が緑であること | merge 済み（`0a672e2`）。`test-solver` の golden 2 本は 2/2 で緑を確認済み |
| #451 | 検証 | `/tmp/nn_avg.py` を退避した状態で 3 seed screen: `ARM=control bash .auto/measure.sh`（`.auto/screen.env` が `CONTROL_SEEDS='2 3 4'` / `EVAL_SEEDS='29000 29320'` を供給）。記録する METRIC: `score_control` / `training_stints_control`（3 のはず）/ `reach_control`、`/tmp/game2048-mix-control.log` に `nn_avg.py` のエラーが無いこと | merge 済み（`9105e47`）。`node scripts/nn_avg.test.mjs` 2/2 は確認済み。`/tmp/game2048-risk-v2.dmp` と `/tmp/game2048-shallow-both-v1.dmp` が要る |
| #450 | 検証 | `zig build test`（速いテスト全ターゲット、`nn_main` が 76 本）+ `zig build test-slow` + `zig build nn -- 0 0 1000 0.003 1 base 30 ai/solver/nn_weights.bin 2` が exit 1 で `does not read train_seed (arg 9)` を出すこと | merge 済み（`96fa3ff`）。`test-nn-main` 72/72、riskmix + `replay_k=50` の拒否は確認済み。`scripts/gate.sh all` は #456 の merge 後に緑になる |
| #447 | 検証 | `zig build test`（速いテスト全ターゲット）+ `zig build test-slow` と `zig build ranking -Doptimize=ReleaseFast -- 1 1 1000 expectimax,expectimax_tt` の JSON（avg score・各局の score / max tile・局数）を base commit の同じ run と比較。`games/s` と `ms/move` は実行ごとに動くので比較しない | merge 済み（`e7e1cad`）。`test-core` 37/37。solver の golden 2 本は base から赤（#456）。slide は 1 手の約 2.5% なので、ms/move の ≥10% 検出器では slide 単体の退行は測れない |
| #413 | 学習 | reservoir 版 pool と現行 pool の A/B（3,250 局 × seed 2/3/4、320 局 holdout） | 実装の merge |
| #418 | 検証 | 同一 pool・seed・重みで 40 局の通常実行 / early stop が一致、`4096 -> 8192` 160 局の wall 削減 | 実装の merge |
| #409 | 検証 | rung 2048 の `total` がフルゲーム `score_320g` を再現するか（70/30 net と shipped で検算、±2%） | 実装の merge（#416 と同時でもよい） |
| #440 | 検証 | control arm を fresh 2 回で SHA-256 と評価行が一致 → cache hit で同じ数字 → 鍵の要素で miss → 連続 3 screen の wall | 実装の merge |
| #424 | 検証 | 160 局 arc で dynamic の wall と CPU time（static 比）、各 game の trace / score / best / stage verdict の一致 | 実装の merge |

## 3. 計測（measure）

| issue | 回すもの | 前提 |
| --- | --- | --- |
| #408 | seen / unseen の 320 枚で `tail_score` と `reach8192` の差（1 アーム ≈150 s） | `EVAL_POOL != DUMP` の実装 |
| #434 | `-Dnn-simd` / `-Dnn-f32` / `GAME2048_ROOT_THREADS=1` を軸ごとに `resume 30 ... 0,2` で回し ms/move の表、0.404 を再現する構成の特定 | なし |
| #435 | `scripts/wasm-nn-bench.mjs` で `?workers=1` on/off の p50 / p95 / max、Chromium 1 局の score 一致と longest task | なし |
| #421 | control / candidate 由来の 2 pool × 2 net の 2x2 表（ショート 40 局 → 必要なら 160 / 320） | #408 と整合 |
| #426 | `max >= 8192` を終局まで記録し、角離脱イベントを分類（`avoidable` 200 個以上、または飽和の証明） | なし（#427 / #428 の前提） |

## 4. 学習・探索（explore）

| issue | 回すもの | 前提 |
| --- | --- | --- |
| #442 | kept soup と shipped を row 2 / row 9 の両方で 320 局（`zig build nn -Doptimize=ReleaseFast -- 0 40 <seed> 0 8 riskmix 30 <weights> 1 - <pool> 40 <row>`） | `/tmp/kept-150k.bin` の存在 |
| #420 | 保存済み trace の offline replay（40 / 80 / 160 局の区画）→ 未使用 seed / pool で fixed-160 との verdict 一致 | trace の存在 |
| #441 | 既存 320 局 trace の offline replay（truncated Wald SPRT、δ1 = +4k / +8k）→ live の early fail | trace の存在、#411 の結論 |
| #433 | `phase_h4` と `phase_h4_mass` の 40 局 → `pairrow 8 <新row>` を 4 シード（row 8 の参照値を同じ 4 シードで先に取る） | 実装 |
| #436 | rung 8192 の arc（`scripts/stage-eval.sh` の `8192:160`）と rung 2048 の `tail_score_320` を downgrade off/on で同じ pool・seed | 実装 |
| #422 | f32 一層目の 2-cell LUT を opt-in microbench（ns/leaf、構築時間、メモリ、値・着手一致） | なし |
| #429 | 2 盤面 packed leaves の microbench（ns/葉、bit 一致、1.3 倍未満ならそこで閉じる） | なし |
| #425 | int8 SIMD leaf の kernel microbench（native / wasm、命令列、値誤差） | なし |
| #415 | quota on/off の A/B（3,250 局 × seed 2/3/4、320 局 holdout） | 実装 |
| #417 | MC target mix 0 / 50%（3,250 局 × seed 2/3/4、320 局 holdout） | #416 の実装 |
| #438 | priority replay あり/なし（5,000 局 × seed 1 → 効けば seed 2/3/4 の 320 局 screen） | 実装 |
| #439 | temporal coherence on/off（5,000 局 × seed 2/3/4、seed-paired 320 局 screen） | 実装 |
| #437 | search2 target の 3 案 × 200 局（発散の有無）→ 生き残った案だけ 5,000 局 × seed 2/3/4 | 実装 |
| #430 | per-move Adam（20k × adam_lr 1e-5 / 1e-4 / 1e-3、SGD 対照）→ 勝った点だけ 100k + `pairw` | 実装 |
| #427 | 修復 start pool と multi-step target（ショート: 未使用の修復 pool で recovery@128 / 生存@128 → 本検証: full game 320 paired） | #426 の結果（`avoidable` イベント） |
| #428 | potential-based shaping（報酬の総和・探索順位・terminal のテスト → ショート → full game 320 paired） | #426 の結果 |

## 5. CPU 以外の待ち

- なし（#431 は close 済み: 完全な棋譜は 2048.club にあるが利用規約で取得できず、他の候補に完全な棋譜が無い。探索範囲は issue に記録）

## 6. コード側（run 不要）

- main に入った: #447 `src/core.zig`（`e7e1cad`）/ #452 `nn_main.zig`（`9f88a80`）/ #446 `nn.zig`（`5201d8e`）/ #443 `solver.zig` + docs（`a3f992c`）/ #451 `scripts/nn_avg.py` + `.auto/measure.sh`（`9105e47`）/ #450 `nn_main.zig`（`96fa3ff`）/ #411 `nn_main.zig` + `scripts/stage-stats.py`（`fbeec0b`）/ #456 `solver.zig` の golden（`0a672e2`）/ #432 `nn.zig` の root pool（`ea1ce16`）/ #412 `nn_main.zig` の trace + `scripts/stage-stats.py`（`45aeb6a`）/ #448 `nn.zig` の slow 分離 + `build.zig` + `scripts/gate.sh` + `scripts/gate.test.mjs`（`6d4d59d`）/ #416 `nn.zig` の pool 素性（`713dc93`）/ #444 `nn_main.zig` の `main` 分割（`cab5ce7`）/ #424 `parallel.zig` の動的割当（`ea67c14`、既定は static）/ #440 `.auto/measure.sh` の control arm cache（`a4f123e`）
- 実行中: #416 の follow-up（`dump.recorder` の接続と `GAME2048_REQUIRE_POOL_HASH` の読みを `nn_main` へ）
- 次波（`nn.zig` / `nn_main.zig` を触るので 1 本ずつ）: #445 → #449 → #414。`nn.zig` に触らないもの（#424 `parallel.zig`、#440 `.auto/measure.sh`、#410 `scripts/stage-stats.py`）は並列で回せる

## 既知の赤（run とは別）

- `scripts/rung-budget.sh`（#455）: **commit 済みの版は `gate.sh fast` が赤**（shfmt 未整形 + shellcheck）。
  作業ツリーでは緑にしてある（shfmt 整形、`read -r ... _ ...` で未使用の hits 列を無視、`case $plan` に
  `*)` の既定、SC2310 の disable 3 行）。ただしこのファイルには未 commit の作業（`PLANS` / `METRIC` / `want`）が
  混ざっているので commit していない。commit するまで、新しい worktree は赤い版を引く。
