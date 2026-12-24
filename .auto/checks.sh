#!/usr/bin/env bash
# Gate: the candidate model must not regress reach4096/reach8192 against the control at the same budget,
# and the starts it trained from must be the ones the recipe asked for (#414).
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
# The screen's own configuration decides whether this run has a candidate arm at all.
# shellcheck disable=SC1091 # the override file is optional and untracked
[[ -f .auto/screen.env ]] && . .auto/screen.env
if [[ "${BASELINE:-0}" == 1 ]]; then
  echo 'baseline run (control only): no candidate gate'
  exit 0
fi
c=/tmp/game2048-mix-eval-control.log
x=/tmp/game2048-mix-eval-candidate.log
[[ -f "$c" && -f "$x" ]]
zig build test-nn -Dslow-tests=false
python3 - <<'PY'
import glob, re


def read(p):
    line = next(x for x in open(p) if x.startswith('nn 2-ply'))
    return (float(re.search(r'avg score=([0-9.]+)', line).group(1)),
            int(re.search(r'reach4096=(\d+)', line).group(1)),
            int(re.search(r'reach8192=(\d+)', line).group(1)))


# One screen can play several spawn tapes (#499: four, since the instrument moved to twelve-seed
# soups). The gate reads every one of them and keeps the tolerance the campaign set per 320-game
# tape (4 games), so one tape's noise cannot fail a recipe that is level on the aggregate -- the
# single-tape read was 1 sigma wide and failed a quarter of level runs.
tapes = sorted(glob.glob('/tmp/game2048-mix-eval-candidate-*.log'))
assert tapes, 'no candidate eval logs'
c = [read('/tmp/game2048-mix-eval-control-' + t.rsplit('-', 1)[1]) for t in tapes]
n = [read(t) for t in tapes]
tol = 4 * len(tapes)
c4, c8 = sum(x[1] for x in c), sum(x[2] for x in c)
n4, n8 = sum(x[1] for x in n), sum(x[2] for x in n)
print('control  ', '%.1f' % (sum(x[0] for x in c) / len(c)), c4, c8, '(%d tapes)' % len(tapes))
print('candidate', '%.1f' % (sum(x[0] for x in n) / len(n)), n4, n8, '(%d tapes)' % len(tapes))
assert n4 >= c4 - tol, 'reach4096 regression'
assert n8 >= c8 - tol, 'reach8192 regression'

# The start census (#414): the recipe names shares, but the boards the net actually starts from are what
# it learns; a deep pool that quietly fell back (risk_min_tile found nothing at that tile) or a draw that
# drifted would move the arm without showing in the score. measure.sh exports GAME2048_START_STATS=1 for
# the candidate, so a missing census is a broken metric, not a skipped check.
log = '/tmp/game2048-mix-candidate.log'
text = open(log).read()


def last(name):
    found = None
    for match in re.finditer(r'^METRIC %s=(\S+)$' % re.escape(name), text, re.M):
        found = match
    assert found, 'no METRIC %s in %s (GAME2048_START_STATS=1)' % (name, log)
    return float(found.group(1))


bands = {b: last('start_share_' + b) for b in ('risk', 'shallow', 'mid', 'opening')}
assert abs(sum(bands.values()) - 1) < 0.01, 'the band shares do not add up: %r' % bands
configured_risk = last('start_configured_risk')
configured_shallow = last('start_configured_shallow')
realized_risk = bands['risk']
realized_shallow = bands['shallow'] + bands['mid']
print('start census: risk %.3f (asked %.2f), mid-depth %.3f (asked %.2f), opening %.3f, redraws %d, fallbacks %d'
      % (realized_risk, configured_risk, realized_shallow, configured_shallow, bands['opening'],
         last('start_risk_redraws'), last('start_risk_fallbacks')))
assert abs(realized_risk - configured_risk) <= 0.02, 'risk share %.3f vs asked %.2f' % (realized_risk, configured_risk)
assert abs(realized_shallow - configured_shallow) <= 0.02, 'mid-depth share %.3f vs asked %.2f' % (realized_shallow, configured_shallow)
PY
