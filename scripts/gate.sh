#!/usr/bin/env bash
# One entry command for every gate. Hooks, CI and hands all call this.
#
#   scripts/gate.sh format [--write]  # zig fmt, shfmt, ruff format
#   scripts/gate.sh lint              # shellcheck, ruff check, node --check
#   scripts/gate.sh test              # zig build test (every fast unit test, CI)
#   scripts/gate.sh test-slow         # zig build test-slow (the slow regression tests, CI)
#   scripts/gate.sh test-fast         # zig build nn + zig build test -Dslow-tests=false
#   scripts/gate.sh test-node         # node --test scripts/*.test.mjs + wasm-sequence.mjs
#   scripts/gate.sh fast              # format + lint (pre-commit)
#   scripts/gate.sh push              # format + lint + test-fast + the solver build (pre-push)
#   scripts/gate.sh all               # format + lint + test + test-slow + wasm + test-node (CI)
#   scripts/gate.sh install           # enable .githooks (core.hooksPath)
#
# The gate is deliberately portable: it needs only the tools below, and every
# one of them comes from `nix develop`.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

ZIG_WANT=0.17.1

usage() {
  sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
}

need() {
  if ! command -v "$1" > /dev/null 2>&1; then
    echo "gate: $1 not found. Run 'nix develop' (the flake provides it) or install $1." >&2
    exit 1
  fi
}

check_zig() {
  need zig
  local have
  have=$(zig version)
  if [[ "$have" != "$ZIG_WANT" ]]; then
    echo "gate: zig $have, but this repo pins $ZIG_WANT. Run inside 'nix develop'." >&2
    exit 1
  fi
}

format() {
  local mode=${1:-check}
  case "$mode" in
    check | --write) ;;
    *)
      echo "gate: format takes --write, not '$mode'" >&2
      exit 2
      ;;
  esac

  check_zig
  need shfmt
  need ruff
  if [[ "$mode" == "--write" ]]; then
    zig fmt build.zig src ai
    shfmt -w -i 2 -ci -sr scripts/*.sh .githooks/pre-commit .githooks/pre-push
    ruff format scripts
  else
    zig fmt --check build.zig src ai
    shfmt -d -i 2 -ci -sr scripts/*.sh .githooks/pre-commit .githooks/pre-push
    ruff format --check scripts
  fi
}

lint() {
  need shellcheck
  need ruff
  need node
  shellcheck scripts/*.sh .githooks/pre-commit .githooks/pre-push
  ruff check scripts
  find scripts -name '*.mjs' -exec node --check {} \;
}

test_python() {
  need python3
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=scripts python3 -m unittest discover -s scripts -p '*_test.py'
}

# The ztests do not link the solver executable, so a reference to a deleted
# field only breaks `zig build nn` (#445 left one and main stopped building).
solver_gate() {
  check_zig
  zig build nn -Doptimize=ReleaseFast
}

test_gate() {
  check_zig
  test_python
  solver_gate
  zig build test
}

# The slow full-game/training regression tests live in their own test root, so `zig build test`
# stays fast and this is the stage that keeps CI covering them.
test_slow_gate() {
  check_zig
  zig build test-slow
}

# The slow regression tests that live in the per-target roots are skipped here; CI runs them via `all`.
test_fast_gate() {
  check_zig
  test_python
  solver_gate
  zig build test -Dslow-tests=false
}

wasm_gate() {
  check_zig
  zig build wasm -Doptimize=ReleaseFast
}

# `scripts/wasm-root.test.mjs` and `scripts/wasm-sequence.mjs` read zig-out/web/game2048.wasm.
test_node_gate() {
  need node
  if [[ ! -f zig-out/web/game2048.wasm ]]; then
    echo "gate: zig-out/web/game2048.wasm is missing. Run 'zig build wasm -Doptimize=ReleaseFast' first." >&2
    exit 1
  fi
  node --test scripts/*.test.mjs
  node scripts/wasm-sequence.mjs
}

install_hooks() {
  need git
  git config core.hooksPath .githooks
  chmod +x scripts/gate.sh .githooks/pre-commit .githooks/pre-push
  echo "gate: core.hooksPath=.githooks (pre-commit: fast, pre-push: push)"
}

case "${1:-}" in
  format)
    format "${2:-check}"
    ;;
  lint)
    lint
    ;;
  test)
    test_gate
    ;;
  test-slow)
    test_slow_gate
    ;;
  test-fast)
    test_fast_gate
    ;;
  test-node)
    test_node_gate
    ;;
  fast)
    format check
    lint
    ;;
  push)
    format check
    lint
    test_fast_gate
    ;;
  all)
    format check
    lint
    test_gate
    test_slow_gate
    wasm_gate
    test_node_gate
    ;;
  install)
    install_hooks
    ;;
  -h | --help)
    usage
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
