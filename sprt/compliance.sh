#!/usr/bin/env bash
# INV-I1: UCI compliance through fastchess's built-in checker (spec Section 4.6, D-023).
#
#   FASTCHESS=/abs/path/fastchess sprt/compliance.sh [--engine PATH] [--record]
#
# Default engine: build-match/engine (built by sprt/run.sh). --engine is for failure tests only and
# cannot be combined with --record. --record writes sprt/results/YYYY-MM-DD-compliance.txt and needs
# ALLOW_PROTECTED=1; that check is a convention (an inline assignment passes it, and the hooks do
# not see writes made by scripts).
#
# Pass rule: fastchess exits 0, prints "Engine passed all compliance checks.", and every one of the
# EXPECTED_STEPS step lines reports Passed. A run that takes longer than TIMEOUT_S is killed and
# fails: fastchess waits up to 10 s for uciok and 60 s for other replies, so a hung engine would
# otherwise hold the check for minutes.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCK="$REPO/sprt/fastchess.lock"
TIMEOUT_S=60
# fastchess v1.8.3-alpha, app/src/engine/compliance.hpp: 40 steps (start, isready, id name and
# author, ucinewgame, positions, go with clock variants, bestmove, info line and score format).
EXPECTED_STEPS=40

engine="$REPO/build-match/engine"
engine_given=0
record=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --engine)
      engine="$2"
      engine_given=1
      shift 2
      ;;
    --record)
      record=1
      shift
      ;;
    *)
      echo "compliance.sh: unknown argument $1" >&2
      exit 2
      ;;
  esac
done

lock_value() { sed -n "s/^$1=//p" "$LOCK"; }

if [[ $record -eq 1 && $engine_given -eq 1 ]]; then
  echo "compliance.sh: refused: --record records build-match/engine only, not --engine" >&2
  exit 2
fi
if [[ $record -eq 1 && "${ALLOW_PROTECTED:-}" != "1" ]]; then
  echo "compliance.sh: refused: --record writes sprt/results/ and needs ALLOW_PROTECTED=1" >&2
  exit 2
fi
if [[ -z "${FASTCHESS:-}" || "${FASTCHESS:0:1}" != "/" || ! -x "$FASTCHESS" ]]; then
  echo "compliance.sh: FASTCHESS must be the absolute path of the fastchess binary" >&2
  exit 2
fi
version_out="$("$FASTCHESS" --version)"
version_line="${version_out%%$'\n'*}"
if [[ "$version_line" != "$(lock_value fastchess_version_line)" ]]; then
  echo "compliance.sh: fastchess version '$version_line' differs from the lock file's '$(lock_value fastchess_version_line)'" >&2
  exit 2
fi
if [[ ! -x "$engine" ]]; then
  echo "compliance.sh: no engine at $engine" >&2
  exit 2
fi

out="$(mktemp -t compliance)"
trap 'rm -f "$out"' EXIT
"$FASTCHESS" --compliance "$engine" >"$out" 2>&1 &
pid=$!
timed_out=0
deadline=$((SECONDS + TIMEOUT_S))
while kill -0 "$pid" 2>/dev/null; do
  if ((SECONDS >= deadline)); then
    timed_out=1
    pkill -KILL -P "$pid" 2>/dev/null || true
    kill -KILL "$pid" 2>/dev/null || true
    break
  fi
  sleep 0.2
done
status=0
wait "$pid" || status=$?

# fastchess colours its step results and rewrites lines with carriage returns.
clean="$(sed $'s/\x1b\\[[0-9;]*m//g' "$out" | tr '\r' '\n' | sed '/^$/d')"
passed_steps="$(grep -cE '^ ?Passed Step [0-9]+:' <<<"$clean" || true)"
failed_steps="$(grep -cE 'Failed Step [0-9]+:' <<<"$clean" || true)"

verdict=pass
reasons=()
if [[ $timed_out -eq 1 ]]; then
  verdict=fail
  reasons+=("timed out after ${TIMEOUT_S} s")
fi
if [[ $status -ne 0 ]]; then
  verdict=fail
  reasons+=("fastchess exit status $status")
fi
if ! grep -qx 'Engine passed all compliance checks.' <<<"$clean"; then
  verdict=fail
  reasons+=("no 'Engine passed all compliance checks.' line")
fi
if [[ "$passed_steps" -ne $EXPECTED_STEPS || "$failed_steps" -ne 0 ]]; then
  verdict=fail
  reasons+=("$passed_steps of $EXPECTED_STEPS steps passed, $failed_steps failed")
fi

record_flag=""
[[ $record -eq 1 ]] && record_flag=" --record"
report="# date: $(date '+%Y-%m-%dT%H:%M:%S%z')
# commit: $(git -C "$REPO" rev-parse HEAD)
# engine: $engine
# engine SHA-256: $(shasum -a 256 "$engine" | cut -d ' ' -f 1)
# fastchess: $version_line
# command: FASTCHESS=$FASTCHESS sprt/compliance.sh$record_flag
# checker: \"\$FASTCHESS\" --compliance <engine>, ${TIMEOUT_S} s timeout
# expected steps: $EXPECTED_STEPS
# exit status: $status
# steps passed: $passed_steps, failed: $failed_steps
# output (colour codes and carriage returns removed):
$clean
# result: $verdict${reasons[*]:+ (${reasons[*]})}"

echo "$report"
if [[ $record -eq 1 ]]; then
  if [[ $verdict != pass ]]; then
    echo "compliance.sh: not recording a failed check" >&2
    exit 1
  fi
  dest="$REPO/sprt/results/$(date +%Y-%m-%d)-compliance.txt"
  mkdir -p "$REPO/sprt/results"
  printf '%s\n' "$report" >"$dest"
  echo "compliance.sh: recorded ${dest#"$REPO"/}"
fi
[[ $verdict == pass ]]
