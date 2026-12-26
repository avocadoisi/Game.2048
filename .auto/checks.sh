#!/usr/bin/env bash
# Gate: the candidate model must not regress reach4096/reach8192 against the control at the same budget,
# and the starts it trained from must be the ones the recipe asked for (#414).
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
c=/tmp/game2048-mix-eval-control.log
x=/tmp/game2048-mix-eval-candidate.log
[[ -f "$c" && -f "$x" ]]
zig build test-nn -Dslow-tests=false
python3 - <<'PY'
import re
def read(p):
    line = next(x for x in open(p) if x.startswith('nn 2-ply'))
    return (float(re.search(r'avg score=([0-9.]+)', line).group(1)),
            int(re.search(r'reach4096=(\d+)', line).group(1)),
            int(re.search(r'reach8192=(\d+)', line).group(1)))
c = read('/tmp/game2048-mix-eval-control.log')
n = read('/tmp/game2048-mix-eval-candidate.log')
print('control  ', c[0], c[1], c[2])
print('candidate', n[0], n[1], n[2])
assert n[1] >= c[1] - 4, 'reach4096 regression'
assert n[2] >= c[2] - 4, 'reach8192 regression'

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
