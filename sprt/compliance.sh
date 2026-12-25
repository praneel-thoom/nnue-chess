#!/usr/bin/env bash
# INV-I1: UCI compliance through fastchess's built-in checker (spec Section 4.6, D-023).
#
#   FASTCHESS=/abs/path/fastchess sprt/compliance.sh [--engine PATH] [--record]
#
# Default engine: build-match/engine (built by sprt/run.sh). --engine is for failure tests only and
# cannot be combined with --record. --record writes sprt/results/YYYY-MM-DD-compliance.txt
# (-2, -3, ... if taken) and needs ALLOW_PROTECTED=1; that check is a convention (an inline
# assignment passes it, and the hooks do not see writes made by scripts). --record also refuses
# unless the tracked tree is clean, build-match/BUILD_INFO's commit is HEAD and the binary's
# SHA-256 equals BUILD_INFO's.
#
# Pass rule: fastchess exits 0, prints "Engine passed all compliance checks.", and every one of the
# EXPECTED_STEPS step lines reports Passed. A run that takes longer than TIMEOUT_S is killed and
# fails: fastchess waits up to 10 s for uciok and 60 s for other replies, so a hung engine would
# otherwise hold the check for minutes.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shown: paths written into a record, repository-relative and without the home directory.
# shellcheck source=sprt/paths.sh
source "$REPO/sprt/paths.sh"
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
# A recorded result names HEAD, so the binary must be the one run.sh built from HEAD's tracked files
# (the same checks as enginetools.b2). Without this a binary left in build-match/ by an earlier
# commit would be recorded under a later one. Untracked files do not count: build-match/ itself is
# untracked. These run before the FASTCHESS check so they need no fastchess binary.
build_info="$REPO/build-match/BUILD_INFO"
build_state=""
if [[ $record -eq 1 ]]; then
  changed="$(git -C "$REPO" status --porcelain --untracked-files=no | cut -c 4- | paste -sd ' ' -)"
  if [[ -n "$changed" ]]; then
    echo "compliance.sh: refused: --record needs a clean tracked tree; changed: $changed" >&2
    exit 2
  fi
  if [[ ! -f "$build_info" ]]; then
    echo "compliance.sh: refused: $build_info missing; run sprt/run.sh --preflight first" >&2
    exit 2
  fi
  head="$(git -C "$REPO" rev-parse HEAD)"
  built_commit="$(sed -n 's/^commit: //p' "$build_info")"
  if [[ "$built_commit" != "$head" ]]; then
    echo "compliance.sh: refused: BUILD_INFO commit $built_commit is not HEAD $head" >&2
    exit 2
  fi
  built_sha="$(sed -n 's/^binary_sha256: //p' "$build_info")"
  if [[ ! -f "$engine" ]]; then
    echo "compliance.sh: refused: no engine at $engine" >&2
    exit 2
  fi
  actual_sha="$(shasum -a 256 "$engine" | cut -d ' ' -f 1)"
  if [[ "$actual_sha" != "$built_sha" ]]; then
    echo "compliance.sh: refused: engine SHA-256 $actual_sha differs from BUILD_INFO's $built_sha" >&2
    exit 2
  fi
  build_state="tracked tree clean; BUILD_INFO commit equals HEAD; SHA-256 equals BUILD_INFO"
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

# An explicit template: GNU mktemp (Linux) refuses "-t compliance" with "too few X's".
out="$(mktemp "${TMPDIR:-/tmp}/compliance.XXXXXX")"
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
# engine: $(shown "$engine")
# engine SHA-256: $(shasum -a 256 "$engine" | cut -d ' ' -f 1)${build_state:+
# build: $build_state}
# fastchess: $version_line
# command: $(shown "FASTCHESS=$FASTCHESS") sprt/compliance.sh$record_flag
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
  # Never overwrite a stored result: a second record on the same date gets -2, -3, ..., as in
  # run.sh run mode. noclobber (set -C) makes the write itself fail if the name was taken meanwhile.
  mkdir -p "$REPO/sprt/results"
  base="$REPO/sprt/results/$(date +%Y-%m-%d)-compliance"
  dest="$base.txt"
  n=2
  while [[ -e "$dest" ]]; do
    dest="$base-$n.txt"
    n=$((n + 1))
  done
  (set -C && printf '%s\n' "$report" >"$dest")
  echo "compliance.sh: recorded ${dest#"$REPO"/}"
fi
[[ $verdict == pass ]]
