# Game.2048

ブラウザで遊ぶ: **https://avocadoisi.github.io/Game.2048/** （wasm、solver は `nn3` 既定で自動再生、`nn2` も選べる。速度も選べる）

Zig で書いた 2048。ゲームロジックを `2048.core` として切り出し、CLI / HTTP サーバー / WASM / solver AI が同じコアを使う。

- Zig **0.17.1**（`std.Io` / `std.process.Init` 系 API）
- `zig build test`（速いユニットテスト）と `zig build test-slow`（遅い回帰テスト）が通ること
- 乱数は注入式で、seed 固定なら同じゲーム・同じ solver の手順が再現する

## 開発方針

simple · short。作らないのが第一、作るのが最後の手段。作らなかった案は issue に残し、その変更が死なせたものは消す。

- コメントは稀に。**挙動はテストが保証し、コメントは説明だけをする。** テストで確かめられることは、コメントではなくテストに書く
- コメントに書くのはテストでは表せない制約だけ——なぜこの形でなければならないか、呼び出し側が守る前提、その数値の出所
- 経緯（どの issue で何を試し、何を却下したか）はコメントに書かない。`docs/solver-history.md` に置く
- 規約は、それを守らせるコードの隣に置く（同じ文言を `.pi/skills/tdd-2048/SKILL.md` の Local rules にも置いている）

層の分け方・nix + zig の土台・gate・wasm の配り方という共通の開発思想は
`vendor/skills-game-core/skills/game-core/SKILL.md` を正とし、ここには繰り返さない。

## クイックスタート

```bash
nix develop                      # Zig 0.17.1 + lint ツール (flake.nix)
zig build test
zig build run                    # 端末で遊ぶ
zig build run -- serve 8080      # http://127.0.0.1:8080/ でブラウザ UI
zig build run -- help
```

- `play`: `w/a/s/d` または `up/left/down/right` で移動、`n` でリセット、`q` で終了
- `serve`: 矢印キー/WASD で操作、`Z` または Undo ボタンで直前の局面に戻る（20 手まで）。
  `GET /api/state`、`POST /api/new`、`POST /api/undo`、`POST /api/move?dir=left`、
  `GET /api/solve?depth=2&algo=nn2`、`GET /api/ranking`。solver の自動再生と速度選択ができる
- 静的配信: `bash scripts/deploy-pages.sh`（ビルド → スモークテスト → `gh-pages` へ push）。
  手元で見るだけなら `zig build wasm -Doptimize=ReleaseFast` のあと `python3 -m http.server 8000 -d zig-out/web`。
- 実験モデル `nn_terminal8192_e1_g5000_s1.bin` は同名 JSON metadata と共に静的配信の `models/` へ置く。
  `nn_weights.bin` の既定埋め込みは置き換えない。
  静的版の方針（既定 `nn3`）と自動再生の速度（既定は最速）は select で選べる。選べる方針は
  ビルドに同梱したものだけで、その一覧は `wasm.policies` が決める（下記）。戻る操作は `Z` か
  Undo ボタンで、サーバ版と同じく 20 手まで（New game で履歴は消える）。
  並列探索は既定で有効（`nn2` / `nn3` / `nn3e` / `nn2e3` / `nn2e4` の候補手を最大 4 worker で探索する）。
  1 局の実測で main thread の long task は 590 → 0、同じ seed で同じスコア 153,332、終局まで
  266 s → 188 s（#435）。`?workers=0` で単一スレッドに戻り、失敗・非対応時も自動で戻る。

## サイズ

| 何 | 大きさ | 中身 |
| --- | ---: | --- |
| `game2048.wasm` | 2,648 KiB | ゲーム + 同梱 solver（`wasm.policies`）+ NN 重み |
| 初期メモリ | 2.44 MiB | `memory.grow` なし。スタック 1 MiB、静的データ 1.4 MiB（うち TT 640 KiB） |
| NN 重み | 575 KB | `@embedFile`（128/32 MLP + 角 2×2 パターンテーブル 34,816 項）。実行時に外部ファイルを取らない |
| 行テーブル | 512 KiB | `src/core.zig` の `row_table`（1 行のマージを引く 65,536 エントリ）。wasm の静的データの大半 |
| n-tuple 表 | 64.6 MiB | wasm には入れない（native の API 専用） |

ブラウザへ配るのは HTML、wasm、JavaScript モジュール 3 ファイル（worker 用 2 つと盤面描画用の `board-view.mjs`）。NN 重みも
wasm に含まれるため、他の外部アセットは要らない。実測（ReleaseFast、V8 上の wasm、1 手あたり）は `nn2` が
9〜14 ms、`nn3` が序盤 0.3〜0.4 s / 盤面が詰まる終盤 4〜80 ms。`nn3` は 1 手ごとにメイン
スレッドを掴むので、遅くして眺めたいときだけ速度を選ぶ（既定は遅延なし）。

## 同梱する方針（`wasm.policies`）

ブラウザに配る wasm に入れる solver は**コードではなく設定ファイル** `wasm.policies` が決める
（1 行 1 名、`#` 以降はコメント）。ページの方針 select はモジュールの `algo_count()` /
`algo_name()` / `algo_score()` / `algo_speed()` から組み立てるので、同梱していない方針は
選べないし、UI とモジュールがずれることもない。select の下には実装の説明ではなく**測った平均
スコアと 1 手の時間**を出す（`policy_info` の `score` と `speed`）。その下の score の詳細
（分布・スコア帯・到達タイル別の平均）は `src/web/ranking.json` から描く（#371）。未知の名前・
重複・n-tuple 表が要る方針（`ntuple`）はビルドエラー。
ネイティブの CLI / HTTP サーバーはこのファイルを見ず、13 方針すべてを持つ。

既定の同梱は 5 つ:

| 方針 | 平均スコア | 1 手（V8） | ページに出る文 |
| --- | ---: | ---: | --- |
| `nn2` | 153,249 | 9〜14 ms | `nn2: 平均 153,249 点 / 1 手 9〜14 ms` |
| `nn3` | 161,979 | 4〜400 ms | `nn3: 平均 161,979 点 / 1 手 4〜400 ms` |
| `nn3e` | 163,759 | 30〜100 ms | `nn3e: 平均 163,759 点 / 1 手 30〜100 ms` |
| `nn2e3` | 153,021 | 2〜40 ms | `nn2e3: 平均 153,021 点 / 1 手 2〜40 ms` |
| `nn2e4` | 170,896 | 2〜430 ms | `nn2e4: 平均 170,896 点 / 1 手 2〜430 ms` |

`nn2e3` / `nn2e4` は #501 の新しい終盤限定の深さ（`phase_e3` → eval 行 59、`phase_e4` → eval 行 60）で、
2-ply のまま空きマスが 2 以下になった終盤だけ 3 手 / 4 手先まで読む。フルゲームの 12 seed soup 計測では
deep 2-ply 比 +3.9%（葉 2.4 倍）/ +12.1%（葉 11.9 倍）で、fresh seeds でも +6,009 / +17,466 と再現。
`nn2e4` は `nn3e`（3 手全面 + 終盤 4 手）と同等以上を約 6 割の葉で得られ、wasm の中央値も
2 ms（`nn3e` は 24 ms）なので、ブラウザの既定（`DEFAULT_POLICY`）を `nn3e` から `nn2e4` に替えた。`nn2e3` / `nn2e4` のスコアと到達率は現行 net（2026-12-22、角 2×2 パターンテーブル付き）の
`zig build ranking -- 8 5 1000 nn2,nn2e3,nn3,nn3e,nn2e4`（40 局）の実測、1 手は V8 on wasm の実測
（node、1 局 5,500〜7,000 手、中央値は約 2 ms で終盤だけ伸びる）。

（スコアは 2026-12-06 の net（70/30 mix）で 80 局（tape seeds 29000..29079、8 range × 10 局、
4 方針を同じ盤面で打つ paired 列）の native 実測。到達率も同じ 80 局: `nn2` は 4096=100% /
8192=93% / 16384=1%、`nn3` は 100% / 95% / 1%、`nn3e` は 100% / 100% / 5%、`nn`（1-ply +
出現1回）は 99% / 60% / 0% で 115,113 点。
`nn2` は `deep`（eval row 2）、`nn3` は `deep3`（eval row 4、node TT なし）、`nn3e` は `phase_h4`
（eval row 8 = 出荷既定）で、どれも同じ net。
1 手の ms はブラウザ（V8 on wasm）の実測で、native の `zig build ranking` の ms/move とは別物。
`nn3e` は Chromium で 1 局 5,781 手を指して 1 手あたり 33.5 ms（seed 1000、スコアは native と同値の
142,928）。wasm 版だけは葉を f64 で評価し、値キャッシュ 65,536・節点表 16,384 を持つ（線形メモリ
3.56 MB）。測っていない方針は `speed` が空で、ページはスコアだけを出す。
実装の説明は `policy_info.description` にあり、CLI と README はそちらを使う。）

`nn3` は序盤ほど高い（3 手探索の枝が多い）。盤面が詰まると `nn2` と変わらない速さになるので、
自動再生の既定は `nn3`、速度は遅延なしにしてある。

`scripts/wasm-smoke.mjs`（`deploy-pages.sh` が必ず走らせる）が、この設定とビルドのずれを止める:
モジュールの一覧が `wasm.policies` と名前も順序も一致すること、各エントリに説明があること、
ページが `algo_count()` から一覧を作っていること、ページの既定（`DEFAULT_POLICY`）が同梱一覧に
含まれること、そして各方針の `solve` が 5 秒以内に返ること（返らない方針はハングとして落とす）。

## コア API

`src/core.zig`。UI も solver もここだけを使う。

- `GameState.gameStart(rng)` / `GameState.move(dir, rng)` / `moveUp/Left/Down/Right`
- `core.mergeLine(line)`: 1 行のスライド + マージ（1 ターン 1 回マージ）
- `spawnRandomTile` / `spawnAt` / `isGameOver` / `core.Direction.parse("up")`
- `core.Tile = u32`（`u16` だと 65536 のマージで溢れる）

`move` は「1 行を取り出す → `mergeLine` → 書き戻す → 変化したときだけ spawn」で全方向を統一している。

## Solver

`ai/solver/`。`2048.core` の公開 API だけを使い、core は solver を知らない。

| policy | 中身 |
|---|---|
| `expectimax`（既定）/ `expectimax_tt` / `expectimax_id` | 手作り評価関数 + expectimax。`_tt` は置換表、`_id` は確率枝刈り付き反復深化（時間予算依存で非決定） |
| `greedy` / `random` | 比較用 |
| `nn` / `nn2` / `nn3` | TD(0) で学習した MLP 価値関数。1-ply + spawn / 2-ply / 3-ply（`nn3` は 25 倍遅い） |
| `nnmcts` / `nnbeam` | NN を葉にした打ち切りロールアウト UCT / ビーム探索（`ranking` には未採用） |
| `ntuple` | n-tuple 表（7 パターン、10M ゲーム学習）の 1-ply。`ai/solver/ntuple_wide_q16.bin`（64.6 MiB）を遅延ロードするので API 専用（WASM 非対応、`ranking` 未採用） |
| `mcts` / `beam` / `ga` | 探索と GA 重みの比較用 |

評価関数は空きマス数・蛇行順の違反ペナルティ・同値隣接ペア（merge）に、monotonic / smoothness / tile_sum を足せる（`solver.Weights`）。

```bash
zig build solve -Doptimize=ReleaseFast -- 5 20 2 7000 expectimax_tt   # runs games depth seed policy
zig build ranking -Doptimize=ReleaseFast -- 8 5 1000                  # 全ポリシー比較 (JSON, latency/throughput 付き)
zig build ranking -Doptimize=ReleaseFast -- 8 5 1000 nn,nn2           # 末尾引数でポリシーを絞る
```

2026-11-25 時点の ranking スナップショット（ReleaseFast、seed 1000、8 run × 5 ゲーム。行ごとに条件が違うので数字は目安）:

`localhost:8080` のUIに出す比較表は `zig build ranking` の JSON をそのまま読む。
表を更新するときは、生成して `src/web/ranking.json` に置き直し、ビルドし直す
（`src/server.zig` が `@embedFile` しているので、置き換えただけでは古いまま）。
静的ページも同じファイルを読む（`zig build wasm` が `zig-out/web/ranking.json` に置き、
`deploy-pages.sh` が一緒に公開する、#371）ので、2 つのページで数字がずれない。

`nn3` は既定のランキング（`policy_info` の `ranked`）には入っていないが、静的ページの既定の
方針なので、載せるファイルだけは名前で指定して含めている。

```bash
zig build ranking -Doptimize=ReleaseFast -- 8 5 1000 \
  nn2,nn,nn3,expectimax_tt,expectimax,mcts,nnbeam,ga,beam,nnmcts,greedy,random > src/web/ranking.json
```

表は avg score と一緒に速度（games/s と 1 手あたり ms）も出す。速度は同じ実行・同じマシン
の相対値なので、他の負荷が載っていると絶対値は動く（順位は動きにくい）。同じ実行がゲームごとの
最終最大タイルと得点を数えているので、選択中のモデルについて次を表の下に出す（#369, #371）:

- **到達率**: そのタイル以上で終わった割合（256〜16384。最終タイルのビンを後ろから足すので、
  実行が区別して数えていないタイルも出せる）
- **分布**: 平均・中央値・最小・最大・標準偏差・局数
- **スコア帯**: 10,000 点ごとに何 % のゲームが入ったか
- **到達タイル別の平均スコア**: そのタイル以上で終わったゲームの平均点（到達率と同じビンの和）

`nn2` は現在の同梱 net で 40 局: 中央値 155,546、最大 243,288（16,384 に 1 局だけ到達）、標準偏差
39,697。得点は 130,000〜180,000 に 30/40 局が入る（旧 64/32 net の行より手数が長く、1 手あたりの
コストも約 2 倍）。

> 同梱 net は 2026-12-05 に差し替えた（[docs/solver-history.md](docs/solver-history.md) の #493）。
> 下の表とこの段落の `nn` / `nn2` / `nn3` 行は**差し替え前の net** の数字なので、強さの目安としては
> 1 段低く読む。取り直しは `zig build ranking -Doptimize=ReleaseFast -- 8 5 1000 nn,nn2,nn3`
> （3-ply の行は 1 時間以上かかる）。

| 手法 | avg score | 到達 | 速度 (games/s) |
|---|---:|---:|---:|
| `nn3`（committed weights, 3-ply） | 147,279 | 8192 | 0.02 |
| `nn2`（committed weights, 40 ゲーム） | 142,295 | 16384 | 0.11 |
| `nn`（committed weights, 1-ply + spawn） | 124,215 | 8192 | 1.2 |
| `expectimax_id`（2 ms/手） | 75,202 | 8192 | — |
| `expectimax_tt`（depth 3） | 59,008 | 8192 | 1.2 |
| `expectimax`（depth 2, 既定） | 35,072 | 4096 | 15 |
| `ntuple` 1-ply（wide 表 10M ゲーム） | 20,014 | 2048 | — |

速度は `zig build ranking` の同じ実行から出した 1 秒あたりのゲーム数（スコアの行とは条件が違う）。
`nn2` は 1 手 11.2 ms で `expectimax` の 39 倍遅いが、スコアは 4 倍。同じ実行の到達率は
`nn3` が 2048 / 4096 / 8192 = 100 / 100 / 88 %、`nn2` が 100 / 95 / 85 %（16,384 は 1/40 局）、
`expectimax` が 80 / 18 / 0 %（ページの表の下に出る数字と同じ）。

`nn` / `ntuple` の数値は手作り評価と違い、学習ゲーム数に強く依存する
（n-tuple の 2-ply は wide 表 10M で 51,951、TD の `nn` は 100k がピークで 400k まで回すと 73,007 に落ちる）。

数字は条件で動く。系譜・却下した案・A/B の履歴は [docs/solver-history.md](docs/solver-history.md)、
評価関数の比較基盤は [docs/evalab.md](docs/evalab.md) にある。

### 学習・実験ランナー

```bash
zig build evalab -Doptimize=ReleaseFast -- "<spec>;<spec>" 5 40 2 4000   # 評価関数の variant 比較
zig build tune   -Doptimize=ReleaseFast                                  # CMA-ES で重みを調整
zig build probe                                                          # 学習型評価の盤面選好を測る
zig build nn     -Doptimize=ReleaseFast -- 20000 100 2000 0.003 - base 30 /tmp/n.bin 1 par
zig build ntuple -Doptimize=ReleaseFast -- 200 20 2000 0.01 base /tmp/t.bin 1
zig build nn-quant -- ai/solver/nn_weights.bin /tmp/nn_weights_q.bin  # f32 -> int16 の変換と一致率 (#170)
zig build ga-rl  -- 16 15 8 2 1 500 100                                  # population generations games depth seed holdout_seed holdout_games
```

入力層の SIMD は実験用に `-Dnn-simd=true` で有効にできる（既定は scalar）。同梱 128/32 重みの
forward の局所計測は `zig build bench-forward -Doptimize=ReleaseFast -Dnn-simd=false` と
`zig build bench-forward -Doptimize=ReleaseFast -Dnn-simd=true` を逐次実行する。12 種の固定盤面を
順に計 100 万回測る microbench であり、ゲーム全体の速度を示すものではない。

引数の意味は各ランナーの usage（引数なしで実行）に出す。variant の実行では重みを `/tmp` などリポジトリ外へ出す。
学習 variant（`nn` の `sym` / `nstep` / `death` など、`ntuple` の `light` / `wide`）の一覧と結果は
[docs/solver-history.md](docs/solver-history.md) を参照。

## ソース構成

| パス | 役割 |
|---|---|
| `src/core.zig` | ゲームロジック（純粋・RNG 注入） |
| `src/cli.zig` / `src/render.zig` / `src/main.zig` | 端末プレイとサブコマンドの振り分け |
| `src/server.zig` / `src/web/` | HTTP サーバー、JSON API、ブラウザ UI |
| `src/wasm.zig` | WASM の C ABI（ゲーム + solver、`@embedFile` で NN 重みを同梱） |
| `wasm.policies` | ブラウザ版 wasm に同梱する方針の一覧（ビルド時設定）。編集すると wasm が再ビルドされる |
| `ai/solver/solver.zig` | expectimax / 評価関数 / 反復深化 |
| `ai/solver/bench.zig` / `stats.zig` / `ranking.zig` / `parallel.zig` | ゲーム実行・集計・並列化 |
| `ai/solver/nn.zig` / `ntuple.zig` | TD(0) の価値関数（MLP / パターン表） |
| `ai/solver/evalab.zig` / `tune.zig` / `probe.zig` / `ga_rl.zig` | 評価関数の比較・調整・分析 |
| `docs/` / `scripts/` | 実験記録、WASM スモークテスト |

## 開発方針

- Core first: ロジックを先に固め、上位層は薄く保つ
- TDD: Red → Green → Refactor。`zig build test` と `zig build test-slow` が常に緑
- Deterministic: seed 固定で再現可能にする（時間予算を使う `expectimax_id` だけは例外）
- 変更は issue → worktree → PR。1 行の docs 修正は main へ直接 commit。手順は global の `dev-workflow` skill（`/skill:dev-workflow`）
- issue は `area:`（系統）と `kind:`（種別）のラベルで分類する。定義と絞り込み方は [docs/issues.md](docs/issues.md)
- 学習は 1 試行 4 時間まで。4 時間で打ち切って評価し、効果が無ければ見送って issue を close する。
  打ち切り時点で伸びていて追加学習に価値があれば `train:more` ラベルを付けて残す
  （[docs/measurement.md](docs/measurement.md) の「学習の時間予算」）

### ゲート（format / lint / test）

入口は 1 つだけ。hook・CI・手元はどれも同じコマンドを呼ぶ。

```bash
nix develop
scripts/gate.sh fast             # commit 前: format + lint
scripts/gate.sh push             # push 前: format + lint + 速いテスト
scripts/gate.sh all              # PR / CI: format + lint + test + test-slow + wasm + test-node
scripts/gate.sh format --write   # 直す（zig fmt / shfmt / ruff format）
scripts/gate.sh install          # nix を使わない場合だけ .githooks を有効化
```

`nix develop` に入ると `core.hooksPath=.githooks` も設定される（pre-commit = `fast`、pre-push = `push`）。
WIP の push は `git push --no-verify` で飛ばせるが、PR では GitHub Actions が同じ `scripts/gate.sh all`
を走らせる。

- format: `zig fmt --check` / `shfmt -d` / `ruff format --check`
- lint: `shellcheck`（`enable=all`。shfmt が担う SC2250・SC2292 と、意図的な fallback の SC2312 だけ
  理由付きで off）、`ruff check`（`select=["ALL"]`。例外は `ruff.toml` に理由付き）、`node --check`
- test: `zig build test`（速いユニットテスト全部、19 ターゲット）と `zig build test-slow`（`ai/solver/nn_slow_test.zig` の
  遅い回帰テスト 58 本）。`all` はこれに `zig build wasm -Doptimize=ReleaseFast` と `node --test scripts/*.test.mjs` を足す
  （node テストは wasm を読むので wasm ビルドの後。wasm が無ければ `test-node` は skip せず失敗する）
- docs と HTML は lint しない。日本語の表を折り返す markdown linter は形を壊すだけで、`src/web/index.html`
  は `scripts/wasm-smoke.mjs` がビルド後の挙動（方針一覧・既定・応答時間）で検査している

## ライセンス

MIT（`LICENSE`）。タイルの配色は Gabriele Cirulli の 2048（MIT）由来で、著作権表示は `NOTICE` に置いている。
