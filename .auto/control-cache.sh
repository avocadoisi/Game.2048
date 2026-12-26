#!/usr/bin/env bash
# Content-addressed store for the control arm of `.auto/measure.sh`: the control is deterministic, so a
# screen that changes only the candidate can reuse the control's weights and evaluation logs instead of
# retraining and re-evaluating them.
#
# Sourced by `.auto/measure.sh`; `control-cache.sh selftest` exercises every function on synthetic files
# and trains nothing.
#
#   cc_material_add NAME VALUE...   append one key element (one line, shell-quoted)
#   cc_key                          sha256 of the material
#   cc_lookup ROOT NAME=PATH...     prints `hit` or `miss <reason>`
#   cc_restore ROOT NAME=PATH...    copy an entry's artifacts back to their paths
#   cc_store ROOT NAME=PATH...      copy artifacts into the entry this material names
#
# One element is one line, so a miss can name the element that changed by comparing the material with
# the last one stored. An entry is a hit only when every artifact still hashes to what the entry
# recorded, so a half-written entry is a miss and is never restored.
set -euo pipefail

cc_material=''

cc_material_reset() {
  cc_material=''
}

cc_fail() {
  printf 'control-cache selftest: %s\n' "$1" >&2
  exit 1
}

cc_expect() { # expected actual what
  if [[ $1 != "$2" ]]; then cc_fail "$3: $2"; fi
}

cc_sha256() {
  shasum -a 256 "$1" | cut -d' ' -f1
}

cc_material_add() { # name value...
  local name=$1 line
  shift
  line=$(
    printf '%s' "$name"
    printf ' %q' "$@"
  )
  cc_material+="$line"$'\n'
}

cc_key() {
  printf '%s' "$cc_material" | shasum -a 256 | cut -d' ' -f1
}

# The `zig build nn` executable is keyed by what builds it, not by a file: the run artifact lives inside
# `.zig-cache` and the train and eval configurations overwrite the same path, so there is no one binary
# to hash. Same sources and same zig, with the build flags in the argv element, are the same executable.
cc_build_inputs() { # path...
  local file
  while IFS= read -r file; do shasum -a 256 "$file"; done < <(find "$@" -type f | LC_ALL=C sort) |
    shasum -a 256 | cut -d' ' -f1
}

# Every knob the nn binary reads is a GAME2048_* variable, and `env NAME=value` only adds to the
# inherited environment, so the exported ones are part of the env of every command the arm runs.
# The names come from `env`, not `compgen -e`: the nix devShell's bash is built without programmable
# completion and has no `compgen`, which keyed every entry on an empty ambient env (#498).
cc_ambient_env() {
  local name
  while IFS= read -r name; do printf '%s=%q\n' "$name" "${!name}"; done < <(env | sed -n 's/^\(GAME2048_[A-Za-z0-9_]*\)=.*/\1/p' | LC_ALL=C sort)
}

cc_diff() { # current stored -> the first element that is not in both
  local cur=$1 old=$2 line name
  while IFS= read -r line; do
    [[ -n $line ]] || continue
    name=${line%% *}
    if ! grep -qxF -- "$line" <<< "$old"; then
      if grep -q "^${name} " <<< "$old"; then printf '%s differs\n' "$name"; else printf '%s is new\n' "$name"; fi
      return 0
    fi
  done <<< "$cur"
  while IFS= read -r line; do
    [[ -n $line ]] || continue
    name=${line%% *}
    if ! grep -q "^${name} " <<< "$cur"; then
      printf '%s is gone\n' "$name"
      return 0
    fi
  done <<< "$old"
  printf 'no difference\n'
}

cc_lookup() { # root name=path...
  local root=$1 pair name key entry have want reason
  shift
  key=$(cc_key)
  entry=$root/$key
  if [[ ! -d $entry ]]; then
    if [[ ! -f $root/last ]]; then
      printf 'miss no stored control\n'
      return 0
    fi
    reason=$(cc_diff "$cc_material" "$(cat "$root/last")")
    if [[ $reason == 'no difference' ]]; then reason='no entry for this key'; fi
    printf 'miss %s\n' "$reason"
    return 0
  fi
  have=''
  if [[ -f $entry/material ]]; then have=$(cc_sha256 "$entry/material"); fi
  if [[ ! -f $entry/manifest || $have != "$key" ]]; then
    rm -rf "$entry"
    printf 'miss entry %s is incomplete (material)\n' "$key"
    return 0
  fi
  for pair in "$@"; do
    name=${pair%%=*}
    want=$(awk -v n="$name" '$1 == n { print $2; exit }' "$entry/manifest")
    have=''
    if [[ -f $entry/$name ]]; then have=$(cc_sha256 "$entry/$name"); fi
    if [[ -z $want || $have != "$want" ]]; then
      rm -rf "$entry"
      printf 'miss entry %s is incomplete (%s)\n' "$key" "$name"
      return 0
    fi
  done
  printf 'hit\n'
}

cc_restore() { # root name=path...
  local root=$1 pair name path key entry
  shift
  key=$(cc_key)
  entry=$root/$key
  for pair in "$@"; do
    name=${pair%%=*}
    path=${pair#*=}
    cp "$entry/$name" "$path"
  done
  printf '%s' "$cc_material" > "$root/last"
}

# The entry is assembled beside the store and moved into place, so a reader never sees a partial one;
# two screens writing one key at once would race here, and measurement is serial by rule.
cc_store() { # root name=path...
  local root=$1 pair name path key entry tmp
  shift
  key=$(cc_key)
  entry=$root/$key
  mkdir -p "$root"
  tmp=$root/.tmp-$key-$$
  rm -rf "$tmp"
  mkdir -p "$tmp"
  for pair in "$@"; do
    name=${pair%%=*}
    path=${pair#*=}
    cp "$path" "$tmp/$name"
    printf '%s %s\n' "$name" "$(cc_sha256 "$tmp/$name")" >> "$tmp/manifest"
  done
  printf '%s' "$cc_material" > "$tmp/material"
  rm -rf "$entry"
  mv "$tmp" "$entry"
  printf '%s' "$cc_material" > "$root/last"
}

cc_selftest() {
  local tmp root a b out verdict first again
  tmp=$(mktemp -d)
  root=$tmp/cache
  a=$tmp/weights.bin
  b=$tmp/eval-1.log
  out=$tmp/restored
  printf 'weights\n' > "$a"
  printf 'nn 2-ply avg score=1234.5 reach4096=1/2 reach8192=3/4\n' > "$b"
  mkdir -p "$out"
  local -a pairs=("weights=$a" "eval_1=$b")

  cc_material=''
  cc_material_add nn_executable zig-0.17.1 deadbeef
  cc_material_add train_argv zig build nn -- 5000 0 9000
  cc_material_add train_env GAME2048_BATCH_SIZE=6
  cc_material_add dump_sha256 "$(cc_sha256 "$a")"
  cc_expect 4 "$(printf '%s' "$cc_material" | grep -c '')" "an element is not one line"
  first=$(cc_key)
  again=$(cc_key)
  cc_expect "$first" "$again" "the key is not stable"

  verdict=$(cc_lookup "$root" "${pairs[@]}")
  cc_expect 'miss no stored control' "$verdict" "empty store"

  cc_store "$root" "${pairs[@]}"
  verdict=$(cc_lookup "$root" "${pairs[@]}")
  cc_expect hit "$verdict" "stored entry"

  cc_restore "$root" "weights=$out/weights.bin" "eval_1=$out/eval-1.log"
  cmp -s "$a" "$out/weights.bin" || cc_fail "restored weights differ"
  cmp -s "$b" "$out/eval-1.log" || cc_fail "restored eval log differs"

  cc_material_add train_env GAME2048_BATCH_SIZE=8
  verdict=$(cc_lookup "$root" "${pairs[@]}")
  cc_expect 'miss train_env differs' "$verdict" "changed element"

  cc_material=''
  cc_material_add nn_executable zig-0.17.1 deadbeef
  cc_material_add train_argv zig build nn -- 5000 0 9000
  cc_material_add train_env GAME2048_BATCH_SIZE=6
  cc_material_add dump_sha256 "$(cc_sha256 "$a")"
  cc_material_add eval_argv zig build nn -- 0 40 29000
  verdict=$(cc_lookup "$root" "${pairs[@]}")
  cc_expect 'miss eval_argv is new' "$verdict" "added element"

  cc_material=''
  cc_material_add nn_executable zig-0.17.1 deadbeef
  cc_material_add train_argv zig build nn -- 5000 0 9000
  cc_material_add train_env GAME2048_BATCH_SIZE=6
  cc_material_add dump_sha256 "$(cc_sha256 "$a")"
  cc_store "$root" "${pairs[@]}"
  : > "$root/$first/eval_1"
  verdict=$(cc_lookup "$root" "${pairs[@]}")
  cc_expect "miss entry $first is incomplete (eval_1)" "$verdict" "truncated entry"
  if [[ -d $root/$first ]]; then cc_fail "the truncated entry was kept"; fi

  verdict=$(cc_lookup "$root" "${pairs[@]}")
  cc_expect 'miss no entry for this key' "$verdict" "after the truncated entry"

  # The ambient env is every exported GAME2048_* knob. The expectations run in a subshell whose own
  # knobs are cleared first, so the caller's environment cannot change what they mean.
  (
    for name in $(env | sed -n 's/^\(GAME2048_[A-Za-z0-9_]*\)=.*/\1/p'); do unset "$name"; done
    cc_expect '' "$(cc_ambient_env)" "no knob is not an empty element"
    GAME2048_THREADS=3 GAME2048_BATCH_SIZE=6
    export GAME2048_THREADS GAME2048_BATCH_SIZE
    cc_expect $'GAME2048_BATCH_SIZE=6\nGAME2048_THREADS=3' "$(cc_ambient_env)" "the exported knobs are not listed in name order"
    GAME2048_SHALLOW_PERCENT=20
    cc_expect $'GAME2048_BATCH_SIZE=6\nGAME2048_THREADS=3' "$(cc_ambient_env)" "an unexported knob is part of the key"
    export GAME2048_SHALLOW_PERCENT
    cc_expect $'GAME2048_BATCH_SIZE=6\nGAME2048_SHALLOW_PERCENT=20\nGAME2048_THREADS=3' "$(cc_ambient_env)" "a newly exported knob is missing"
  )

  rm -rf "$tmp"
  printf 'control-cache selftest: ok\n'
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  cc_selftest "$@"
fi
