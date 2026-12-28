#!/usr/bin/env bash
# SPRT runner (spec Section 9, D-023). See sprt/README.md for the modes and what each writes.
#
#   sprt/run.sh --dry-run [--unmerged]
#   sprt/run.sh --preflight
#   sprt/run.sh --canary
#   sprt/run.sh --determinism --rounds N --concurrency C
#   sprt/run.sh --determinism-compare RUN_ID RUN_ID RUN_ID [--record]
#   sprt/run.sh [--unmerged]                       run mode: the SPRT itself
#
#   --config FILE      a committed config under sprt/configs/ (default m2-hce-vs-material.conf)
#   Test only, with --preflight, --canary or --determinism and without --record:
#   --test-lock FILE   --test-config FILE   --test-skip book-count
#
# Environment: FASTCHESS (absolute path of the pinned fastchess binary), SPRT_PINNED_BOOK (the
# pinned .epd), SPRT_BOOK (its shuffled copy), SPRT_RUNS (run directories, outside the repository).
#
# Checks, in order, stopping at the first failure (plan 08 Section 4):
#   1 fastchess version   3 Python environment   2 book (after 3: it runs in Python)
#   4 ALLOW_PROTECTED (run mode, --record)
#   5 clean tree          6 ancestor of local origin/main (run mode)   7 build   8 Bench: line
#   9 compliance          10 canary (canary and run modes)
#
# The ALLOW_PROTECTED=1 check is a convention: an inline assignment passes it, and the hooks do not
# see writes made by scripts.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shown: paths written into a record, repository-relative and without the home directory.
# shellcheck source=sprt/paths.sh
source "$REPO/sprt/paths.sh"
BUILD="$REPO/build-match"
ENGINE="$BUILD/engine"
LOCK="$REPO/sprt/fastchess.lock"
CONFIG="$REPO/sprt/configs/m2-hce-vs-material.conf"
CANARY_PAIRS=4
# No growth of the PGN or of fastchess's output for this long means a hung engine: fastchess has no
# timeout on bestmove under a node limit. Games take well under a second at 25,000 nodes, and CI has
# shown wall-time swings of about 2x, so 5 minutes leaves a wide margin.
WATCHDOG_S=300

mode=run
unmerged=0
record=0
rounds=""
concurrency_override=""
compare_ids=()
test_mode=0
test_skip=()

say() {
  if [[ $test_mode -eq 1 ]]; then echo "[run.sh TEST] $*"; else echo "[run.sh] $*"; fi
}
die() {
  say "FAIL: $*" >&2
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) mode=dry-run; shift ;;
    --preflight) mode=preflight; shift ;;
    --canary) mode=canary; shift ;;
    --determinism) mode=determinism; shift ;;
    --determinism-compare)
      mode=determinism-compare
      shift
      while [[ $# -gt 0 && "$1" != --* ]]; do
        compare_ids+=("$1")
        shift
      done
      ;;
    --rounds) rounds="$2"; shift 2 ;;
    --concurrency) concurrency_override="$2"; shift 2 ;;
    --record) record=1; shift ;;
    --unmerged) unmerged=1; shift ;;
    --config)
      CONFIG="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
      shift 2
      ;;
    --test-lock) LOCK="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; test_mode=1; shift 2 ;;
    --test-config) CONFIG="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; test_mode=1; shift 2 ;;
    --test-skip)
      [[ "$2" == book-count ]] || die "--test-skip accepts only book-count"
      test_skip+=("$2")
      test_mode=1
      shift 2
      ;;
    *) die "unknown argument $1" ;;
  esac
done

# Argument rules ---------------------------------------------------------------------------------
if [[ $test_mode -eq 1 ]]; then
  case "$mode" in
    preflight | canary | determinism) ;;
    *) die "--test-lock, --test-config and --test-skip are refused in $mode mode" ;;
  esac
  [[ $record -eq 0 ]] || die "--test-lock, --test-config and --test-skip are refused with --record"
else
  case "$CONFIG" in
    "$REPO"/sprt/configs/*.conf) ;;
    *) die "--config must name a file under sprt/configs/" ;;
  esac
  git -C "$REPO" ls-files --error-unmatch "${CONFIG#"$REPO"/}" >/dev/null 2>&1 ||
    die "config ${CONFIG#"$REPO"/} is not committed"
fi
if [[ $record -eq 1 && "$mode" != determinism-compare ]]; then
  die "--record applies to --determinism-compare only (run mode always records)"
fi
if [[ $unmerged -eq 1 && "$mode" != run && "$mode" != dry-run ]]; then
  die "--unmerged applies to run mode and --dry-run only"
fi
if [[ "$mode" == determinism ]]; then
  [[ "$rounds" =~ ^[1-9][0-9]*$ ]] || die "--determinism needs --rounds N"
  [[ "$concurrency_override" =~ ^[1-9][0-9]*$ ]] || die "--determinism needs --concurrency C"
elif [[ -n "$rounds" || -n "$concurrency_override" ]]; then
  die "--rounds and --concurrency apply to --determinism only"
fi

# Lock file and config ---------------------------------------------------------------------------
kv() { # kv FILE KEY: the value of KEY, outer double quotes removed; no shell evaluation
  local line
  line="$(grep -E "^$2=" "$1" | tail -n 1 || true)"
  line="${line#*=}"
  line="${line#\"}"
  line="${line%\"}"
  printf '%s' "$line"
}
[[ -f "$LOCK" ]] || die "no lock file $LOCK"
[[ -f "$CONFIG" ]] || die "no config $CONFIG"
for key in fastchess_tag fastchess_commit fastchess_version_line book_name book_url book_sha256 \
  book_positions shuffle_seed shuffled_sha256; do
  [[ -n "$(kv "$LOCK" "$key")" ]] || die "lock file has no $key"
done
test_id="$(kv "$CONFIG" test_id)"
e1_name="$(kv "$CONFIG" engine1_name)"
e1_opts="$(kv "$CONFIG" engine1_options)"
e2_name="$(kv "$CONFIG" engine2_name)"
e2_opts="$(kv "$CONFIG" engine2_options)"
limit="$(kv "$CONFIG" limit)"
tc="$(kv "$CONFIG" tc)"
concurrency="$(kv "$CONFIG" concurrency)"
pairs_max="$(kv "$CONFIG" pairs_max)"
book_order="$(kv "$CONFIG" book_order)"
book_start="$(kv "$CONFIG" book_start)"
sprt="$(kv "$CONFIG" sprt)"
adjudication="$(kv "$CONFIG" adjudication)"

[[ "$limit" =~ ^nodes=([0-9]+)$ ]] || die "only a nodes= limit is supported (config: '$limit')"
nodes="${BASH_REMATCH[1]}"
[[ -z "$tc" ]] || die "a time control is not supported by this version (config tc='$tc')"
[[ "$adjudication" =~ ^maxmoves=([0-9]+)$ ]] || die "only maxmoves= adjudication is supported"
maxmoves="${BASH_REMATCH[1]}"
[[ "$book_order" == sequential ]] || die "book_order must be sequential"
[[ "$pairs_max" =~ ^[0-9]+$ && "$book_start" =~ ^[0-9]+$ && "$concurrency" =~ ^[0-9]+$ ]] ||
  die "pairs_max, book_start and concurrency must be integers"

# Environment ------------------------------------------------------------------------------------
need_abs() { # need_abs NAME: the variable must hold an absolute path outside the repository
  local value="${!1:-}"
  [[ -n "$value" && "${value:0:1}" == / ]] || die "$1 must be set to an absolute path"
  case "$value/" in "$REPO"/*) die "$1 must be outside the repository" ;; esac
}
if [[ "$mode" != dry-run && "$mode" != determinism-compare ]]; then
  need_abs FASTCHESS
  need_abs SPRT_PINNED_BOOK
  need_abs SPRT_BOOK
fi
if [[ "$mode" != dry-run ]]; then
  need_abs SPRT_RUNS
fi
FASTCHESS="${FASTCHESS:-<FASTCHESS>}"
SPRT_BOOK="${SPRT_BOOK:-<SPRT_BOOK>}"
SPRT_RUNS="${SPRT_RUNS:-<SPRT_RUNS>}"

head_sha="$(git -C "$REPO" rev-parse HEAD)"
run_id="$(date +%Y%m%d-%H%M%S)-${head_sha:0:7}-$mode"
if [[ $test_mode -eq 1 ]]; then run_id="$run_id-TEST"; fi
RUN_DIR="$SPRT_RUNS/$run_id"

# The fastchess command ---------------------------------------------------------------------------
engine_args() { # engine_args NAME "K=V K=V"
  local name="$1" opt
  local -a out=(-engine "cmd=$ENGINE" "name=$name")
  # shellcheck disable=SC2086 # the options field is a space-separated list
  for opt in $2; do out+=("option.$opt"); done
  printf '%s\n' "${out[@]}"
}
build_command() { # build_command DIR ROUNDS CONCURRENCY WITH_SPRT
  local dir="$1" n="$2" conc="$3" with_sprt="$4"
  cmd=("$FASTCHESS")
  local line
  while IFS= read -r line; do cmd+=("$line"); done < <(engine_args "$e1_name" "$e1_opts")
  while IFS= read -r line; do cmd+=("$line"); done < <(engine_args "$e2_name" "$e2_opts")
  cmd+=(-each proto=uci "nodes=$nodes")
  cmd+=(-openings "file=$SPRT_BOOK" format=epd "order=$book_order" "start=$book_start")
  cmd+=(-games 2 -rounds "$n" -repeat -concurrency "$conc" -maxmoves "$maxmoves")
  if [[ "$with_sprt" == 1 ]]; then
    local -a s
    read -r -a s <<<"$sprt"
    cmd+=(-sprt "${s[@]}")
  fi
  cmd+=(-report penta=true -ratinginterval 10)
  cmd+=(-pgnout "file=$dir/games.pgn" -log "file=$dir/engines.log" level=info engine=true)
}
quoted() { local q; printf -v q '%q ' "$@"; printf '%s' "${q% }"; }

# Checks -----------------------------------------------------------------------------------------
check_fastchess() {
  [[ -x "$FASTCHESS" ]] || die "check 1: no executable at FASTCHESS=$FASTCHESS"
  local out
  out="$("$FASTCHESS" --version)"
  fastchess_version="${out%%$'\n'*}"
  [[ "$fastchess_version" == "$(kv "$LOCK" fastchess_version_line)" ]] ||
    die "check 1: fastchess version '$fastchess_version' differs from the lock file's '$(kv "$LOCK" fastchess_version_line)'"
  say "check 1 passed: $fastchess_version"
}
check_book() {
  local -a skip=()
  local s
  for s in "${test_skip[@]+"${test_skip[@]}"}"; do
    [[ "$s" == book-count ]] && skip=(--skip count)
  done
  py -m enginetools.book check --book "$SPRT_PINNED_BOOK" --shuffled "$SPRT_BOOK" --lock "$LOCK" \
    --pairs-max "$pairs_max" "${skip[@]+"${skip[@]}"}" || die "check 2: book check failed"
  say "check 2 passed: book $(kv "$LOCK" book_name), shuffled copy $(kv "$LOCK" shuffled_sha256)"
}
py() { (cd "$REPO/train" && uv run --frozen --no-sync --offline python "$@"); }
check_python() {
  [[ -d "$REPO/train/.venv" ]] || die "check 3: no Python environment at train/.venv (cd train && uv sync)"
  py -c "import enginetools" || die "check 3: cannot import enginetools with uv run --frozen --no-sync --offline"
  say "check 3 passed: Python environment"
}
check_protected() {
  [[ "${ALLOW_PROTECTED:-}" == 1 ]] || die "check 4: writing sprt/results/ needs ALLOW_PROTECTED=1 (a protected session)"
  say "check 4 passed: ALLOW_PROTECTED=1"
}
tree_status() { git -C "$REPO" status --porcelain --untracked-files=all; }
check_clean() {
  local dirty
  dirty="$(tree_status | grep -v '^?? sprt/results/' || true)"
  [[ -z "$dirty" ]] || die "check 5: the tree is not clean:"$'\n'"$dirty"
  # paste joins without a trailing separator; tr '\n' ' ' left a trailing space (D-028).
  untracked_results="$(tree_status | sed -n 's/^?? //p' | paste -sd ' ' -)"
  say "check 5 passed: clean tree${untracked_results:+ (untracked results: $untracked_results)}"
}
check_main() {
  origin_main="$(git -C "$REPO" rev-parse --verify --quiet origin/main || echo none)"
  if [[ $unmerged -eq 1 ]]; then
    main_state="unmerged commit (--unmerged)"
    say "check 6 skipped: --unmerged"
    return
  fi
  [[ "$origin_main" != none ]] || die "check 6: no local origin/main"
  git -C "$REPO" merge-base --is-ancestor HEAD origin/main ||
    die "check 6: HEAD is not an ancestor of the local origin/main ($origin_main); fetch first, or --unmerged for a per-change test"
  main_state="main (ancestor of the local origin/main)"
  say "check 6 passed: HEAD is an ancestor of origin/main $origin_main"
}
configure_line="cmake -S $REPO -B $BUILD -G Ninja -DCMAKE_BUILD_TYPE=Release -DNNUE_WERROR=ON -DNNUE_BUILD_TESTS=OFF"
build_engine() {
  # shellcheck disable=SC2086 # configure_line is split into words on purpose
  $configure_line >"$RUN_DIR/build.log" 2>&1 || die "check 7: configure failed (see $RUN_DIR/build.log)"
  ninja -C "$BUILD" engine >>"$RUN_DIR/build.log" 2>&1 || die "check 7: build failed (see $RUN_DIR/build.log)"
  compiler="$(sed -n 's/^CMAKE_CXX_COMPILER:[A-Z]*=//p' "$BUILD/CMakeCache.txt")"
  compiler_version="$("$compiler" --version 2>&1 | head -n 1 || true)"
  binary_sha="$(shasum -a 256 "$ENGINE" | cut -d ' ' -f 1)"
  {
    echo "commit: $head_sha"
    echo "configure: $configure_line"
    echo "compiler: $compiler"
    echo "compiler_version: $compiler_version"
    echo "binary_sha256: $binary_sha"
  } >"$BUILD/BUILD_INFO"
  read_uci_options
  say "check 7 passed: built $ENGINE ($binary_sha); uci options listed, Threads option $engine_threads"
}
# The engine's own option list, for the results header: with no Threads option offered, fastchess
# cannot set a thread count (the footer shows from the log that none was sent). Both header lines
# come from the one parsed list. A binary that lists no options stops the run here, so a results
# header can never lack this proof (D-028).
read_uci_options() {
  local out line
  local -a options=()
  out="$(printf 'uci\nquit\n' | "$ENGINE")" || die "check 7: $ENGINE failed on uci"
  grep -qx 'uciok' <<<"$out" || die "check 7: $ENGINE did not answer uci with uciok"
  while IFS= read -r line; do
    if [[ "$line" == "option name "* ]]; then options+=("$line"); fi
  done <<<"$out"
  [[ ${#options[@]} -gt 0 ]] || die "check 7: $ENGINE lists no uci options"
  local i
  engine_uci_options="${options[0]}"
  for ((i = 1; i < ${#options[@]}; i++)); do engine_uci_options+=" | ${options[i]}"; done
  engine_threads="not offered"
  for line in "${options[@]}"; do
    if [[ "$line" == "option name Threads "* ]]; then engine_threads="offered"; fi
  done
}
check_bench() {
  (cd "$REPO" && cmake -DENGINE="$ENGINE" -DCOMMIT=HEAD -P "$REPO/cmake/check_bench_commit.cmake") \
    >"$RUN_DIR/bench-check.log" 2>&1 || {
    tail -n 3 "$RUN_DIR/bench-check.log" >&2
    die "check 8: engine bench does not match HEAD's Bench: line"
  }
  bench_total="$(sed -n 's/^bench output: //p' "$RUN_DIR/bench-check.log")"
  say "check 8 passed: bench $bench_total equals HEAD's Bench: line"
}
check_compliance() {
  FASTCHESS="$FASTCHESS" "$REPO/sprt/compliance.sh" >"$RUN_DIR/preflight.log" 2>&1 || {
    tail -n 3 "$RUN_DIR/preflight.log" >&2
    die "check 9: compliance failed (see $RUN_DIR/preflight.log)"
  }
  say "check 9 passed: compliance ($RUN_DIR/preflight.log)"
}

# Playing ----------------------------------------------------------------------------------------
# play DIR: runs "${cmd[@]}" in DIR with a watchdog; sets play_status and abort_reason.
play() {
  local dir="$1"
  abort_reason=""
  (cd "$dir" && exec "${cmd[@]}") >"$dir/fastchess.out" 2>&1 &
  fc_pid=$!
  caffeinate -i -w "$fc_pid" &
  local last_size=-1 size quiet_since=$SECONDS
  while kill -0 "$fc_pid" 2>/dev/null; do
    sleep 5
    size=$(($(stat -f %z "$dir/fastchess.out" 2>/dev/null || echo 0) + $(stat -f %z "$dir/games.pgn" 2>/dev/null || echo 0)))
    if [[ $size -ne $last_size ]]; then
      last_size=$size
      quiet_since=$SECONDS
    elif ((SECONDS - quiet_since >= WATCHDOG_S)); then
      abort_reason="watchdog: no output for ${WATCHDOG_S} s"
      kill -TERM "$fc_pid" 2>/dev/null || true
      sleep 5
      pkill -KILL -P "$fc_pid" 2>/dev/null || true
      kill -KILL "$fc_pid" 2>/dev/null || true
      break
    fi
  done
  play_status=0
  wait "$fc_pid" || play_status=$?
  fc_pid=""
  if [[ -z "$abort_reason" && $play_status -ne 0 ]]; then
    abort_reason="fastchess exit status $play_status"
  fi
  if grep -q "no recover option set" "$dir/fastchess.out"; then
    abort_reason="${abort_reason:+$abort_reason; }engine stalled or disconnected"
  fi
}
# shellcheck disable=SC2329 # invoked through trap
on_signal() {
  if [[ -n "${fc_pid:-}" ]]; then
    kill -INT "$fc_pid" 2>/dev/null || true
  fi
  interrupted=1
}
interrupted=0
fc_pid=""

abort_args() { # sets aargs to --abort-reason REASON when play() recorded one
  aargs=()
  if [[ -n "$abort_reason" ]]; then aargs=(--abort-reason "$abort_reason"); fi
}
footer_args() { # footer_args DIR: common footer arguments
  printf '%s\n' --pgn "$1/games.pgn" --log "$1/engines.log" --output "$1/fastchess.out" \
    --book "$SPRT_BOOK" --book-start "$book_start" --engine1 "$e1_name"
}

run_canary() {
  local dir="$RUN_DIR/canary" before after
  mkdir -p "$dir"
  before="$(tree_status)"
  build_command "$dir" "$CANARY_PAIRS" "$concurrency" 0
  quoted "${cmd[@]}" >"$dir/command.txt"
  say "canary: $CANARY_PAIRS pairs at fixed rounds, SPRT off"
  play "$dir"
  local -a fargs=()
  local line
  while IFS= read -r line; do fargs+=("$line"); done < <(footer_args "$dir")
  abort_args
  py -m enginetools.footer "${fargs[@]}" --rounds "$CANARY_PAIRS" \
    "${aargs[@]+"${aargs[@]}"}" >"$dir/footer.txt" || {
    cat "$dir/footer.txt" >&2
    die "check 10: canary run aborted (see $dir)"
  }
  py -m enginetools.canary --log "$dir/engines.log" --pgn "$dir/games.pgn" \
    --output "$dir/fastchess.out" --go "go nodes $nodes" --engine1 "$e1_name" --options1 "$e1_opts" \
    --engine2 "$e2_name" --options2 "$e2_opts" >"$dir/canary.txt" || {
    cat "$dir/canary.txt" >&2
    die "check 10: canary failed (see $dir/canary.txt)"
  }
  after="$(tree_status)"
  [[ "$before" == "$after" ]] || die "check 10: the canary changed the working tree (R14)"
  say "check 10 passed: canary ($(tail -n 1 "$dir/canary.txt"))"
}

write_run_info() { # write_run_info DIR ROUNDS CONCURRENCY OVERRIDES
  {
    echo "run id: $run_id"
    echo "mode: $mode"
    echo "commit: $head_sha"
    echo "binary sha256: $binary_sha"
    echo "rounds: $2"
    echo "concurrency: $3"
    echo "overrides: $4"
    echo "command: $(shown "$(quoted "${cmd[@]}")")"
    # Spec 1.4 fields for the determinism file, which is built from these files (D-028).
    echo "compiler: ${compiler:-}"
    echo "compiler version: ${compiler_version:-}"
    echo "configure: $(shown "$configure_line")"
    echo "machine: $(machine_line)"
    if [[ $test_mode -eq 1 ]]; then echo "TEST: test-only path (lock $LOCK, config $CONFIG)"; fi
  } >"$1/run-info.txt"
}
machine_line() { # the newest machine file, model and chip, and OS
  local machine_file
  machine_file="$(cd "$REPO" && find sprt/results -name '*-machine.txt' 2>/dev/null | sort | tail -n 1 || true)"
  echo "${machine_file:-no machine file}; $(sysctl -n hw.model) $(sysctl -n machdep.cpu.brand_string); $(sw_vers -productName) $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
}

header() { # the results header, one "# key: value" per line
  if [[ $test_mode -eq 1 ]]; then echo "# TEST: test-only path; not a result"; fi
  echo "# date: $(date '+%Y-%m-%dT%H:%M:%S%z')"
  echo "# run id: $run_id"
  echo "# engine commit: $head_sha"
  echo "# clean tree: yes${untracked_results:+ (untracked under sprt/results/: $untracked_results)}"
  echo "# branch state: ${main_state:-not checked}"
  echo "# local origin/main: ${origin_main:-not read}"
  echo "# machine: $(machine_line)"
  echo "# compiler: ${compiler_version:-not built} (${compiler:-})"
  echo "# configure: $(shown "$configure_line")"
  echo "# bench: ${bench_total:-not run}; HEAD's Bench: line $(git -C "$REPO" log -1 --format=%B HEAD | sed -n 's/^Bench: //p' | sort -u | paste -sd ' ' -)"
  echo "# binary SHA-256: ${binary_sha:-not built}"
  echo "# engine uci options: ${engine_uci_options:-not built}"
  echo "# engine Threads option: ${engine_threads:-not built}"
  # The version line already starts with "fastchess" (D-028).
  echo "# compliance: ${compliance_state:-not run}; ${fastchess_version:-fastchess not checked}"
  echo "# fastchess pin: $(kv "$LOCK" fastchess_tag) $(kv "$LOCK" fastchess_commit)"
  echo "# book: $(kv "$LOCK" book_name) $(kv "$LOCK" book_url) SHA-256 $(kv "$LOCK" book_sha256), $(kv "$LOCK" book_positions) lines"
  echo "# shuffle seed: $(kv "$LOCK" shuffle_seed); shuffled SHA-256 $(kv "$LOCK" shuffled_sha256)"
  echo "# config: ${CONFIG#"$REPO"/}"
  sed 's/^/#   /' "$CONFIG"
  echo "# command: $(shown "$(quoted "${cmd[@]}")")"
  echo "# run directory: $(shown "$RUN_DIR")"
  echo "# caffeinate: caffeinate -i -w <fastchess pid>"
  echo "# watchdog: ${WATCHDOG_S} s without growth of the PGN or the runner output"
}

# Modes ------------------------------------------------------------------------------------------
if [[ "$mode" == dry-run ]]; then
  if [[ $unmerged -eq 1 ]]; then
    main_state="unmerged commit (--unmerged)"
  else
    main_state="main (not checked in a dry run)"
  fi
  build_command "$RUN_DIR" "$pairs_max" "$concurrency" 1
  header
  exit 0
fi

if [[ "$mode" == determinism-compare ]]; then
  [[ ${#compare_ids[@]} -ge 2 ]] || die "--determinism-compare needs at least two run ids"
  [[ $record -eq 0 ]] || check_protected
  dirs=()
  for id in "${compare_ids[@]}"; do
    [[ -d "$SPRT_RUNS/$id" ]] || die "no run directory $SPRT_RUNS/$id"
    [[ "$id" != *-TEST ]] || die "$id is a test-only run"
    dirs+=("$SPRT_RUNS/$id")
  done
  if [[ $record -eq 1 ]]; then
    # enginetools.determinism writes this name, or -2, -3, ... if it exists (never overwrites),
    # and prints the name it used.
    dest="$REPO/sprt/results/$(date +%Y-%m-%d)-determinism.txt"
    py -m enginetools.determinism "${dirs[@]}" --record "$dest" \
      --command "sprt/run.sh --determinism-compare ${compare_ids[*]} --record"
  else
    py -m enginetools.determinism "${dirs[@]}"
  fi
  exit 0
fi

mkdir -p "$RUN_DIR"
say "run directory $RUN_DIR"
check_fastchess
# Check 3 runs before check 2: the book check is written in Python, so a missing environment would
# otherwise surface as a book failure.
check_python
check_book
[[ "$mode" == run ]] && check_protected
check_clean
[[ "$mode" == run ]] && check_main
build_engine
check_bench
check_compliance
compliance_state="pass ($(date '+%Y-%m-%d'))"

case "$mode" in
  preflight)
    say "preflight passed"
    exit 0
    ;;
  canary)
    run_canary
    exit 0
    ;;
  determinism)
    build_command "$RUN_DIR" "$rounds" "$concurrency_override" 0
    write_run_info "$RUN_DIR" "$rounds" "$concurrency_override" \
      "-rounds $rounds (config pairs_max $pairs_max); -concurrency $concurrency_override (config $concurrency); no -sprt"
    say "determinism: $rounds pairs at fixed rounds, SPRT off, concurrency $concurrency_override"
    play "$RUN_DIR"
    fargs=()
    while IFS= read -r line; do fargs+=("$line"); done < <(footer_args "$RUN_DIR")
    abort_args
    py -m enginetools.footer "${fargs[@]}" --rounds "$rounds" \
      "${aargs[@]+"${aargs[@]}"}" | tee "$RUN_DIR/footer.txt" ||
      die "determinism run aborted (see $RUN_DIR)"
    say "determinism run $run_id done"
    exit 0
    ;;
esac

# Run mode: canary, then the SPRT.
run_canary
build_command "$RUN_DIR" "$pairs_max" "$concurrency" 1
write_run_info "$RUN_DIR" "$pairs_max" "$concurrency" "none"
mkdir -p "$REPO/sprt/results"
results="$REPO/sprt/results/$(date +%Y-%m-%d)-$test_id.txt"
n=2
while [[ -e "$results" ]]; do
  results="$REPO/sprt/results/$(date +%Y-%m-%d)-$test_id-$n.txt"
  n=$((n + 1))
done
start_s=$SECONDS
{
  header
  echo "# start: $(date '+%Y-%m-%dT%H:%M:%S%z')"
  echo "# status: running (if this is the last line, the run was interrupted; the runner output is in the run directory)"
} >"$results"
say "results file ${results#"$REPO"/}"
trap on_signal INT TERM
play "$RUN_DIR"
trap - INT TERM
if [[ $interrupted -eq 1 ]]; then abort_reason="${abort_reason:+$abort_reason; }interrupted by a signal (owner abort)"; fi
fargs=()
while IFS= read -r line; do fargs+=("$line"); done < <(footer_args "$RUN_DIR")
footer_status=0
abort_args
py -m enginetools.footer "${fargs[@]}" --sprt "$sprt" --pairs-max "$pairs_max" \
  "${aargs[@]+"${aargs[@]}"}" >"$RUN_DIR/footer.txt" || footer_status=$?
{
  echo "# end: $(date '+%Y-%m-%dT%H:%M:%S%z')"
  echo "# wall time: $((SECONDS - start_s)) s"
  echo "# runner output follows, verbatim"
  cat "$RUN_DIR/fastchess.out"
  echo "# runner output ends"
  echo "# note: any Elo figure above is printed by the runner, biased by early stopping, and not an estimate"
  echo "# note: the runner prints 'H1 was accepted' whenever the last scheduled game ends inside the bounds; the verdict below comes from the LLR and the bounds"
  cat "$RUN_DIR/footer.txt"
} >>"$results"
say "results written to ${results#"$REPO"/}"
tail -n 3 "$RUN_DIR/footer.txt"
exit "$footer_status"
