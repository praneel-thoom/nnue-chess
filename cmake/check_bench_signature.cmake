# Compares the bench total with bench/signature.txt (spec INV-I2, docs/decisions.md D-025). Used by
# the CI job bench-signature on every event and by the local ctest bench_signature:
#
#   cmake -DSIGNATURE=bench/signature.txt -DENGINE=build/engine -P cmake/check_bench_signature.cmake
#   cmake -DSIGNATURE=bench/signature.txt -DBENCH_OUTPUT=<saved stdout> -P cmake/check_bench_signature.cmake
#
# Exactly one of ENGINE (run `ENGINE bench`) or BENCH_OUTPUT (a saved standard output of `bench`)
# must be given. CI uses BENCH_OUTPUT so that the output it compares is the same file it uploads
# for the cross-platform agreement check. Fails if the signature file is missing or not in the
# format of bench_signature_format.cmake, if the engine exits non-zero, if the output does not end
# with a "Nodes searched:" line, or if the two totals differ.

include("${CMAKE_CURRENT_LIST_DIR}/bench_signature_format.cmake")

set(usage "usage: cmake -DSIGNATURE=<file> (-DENGINE=<engine> | -DBENCH_OUTPUT=<file>) -P check_bench_signature.cmake")
if(NOT DEFINED SIGNATURE OR SIGNATURE STREQUAL "")
  message(FATAL_ERROR "SIGNATURE is not set\n${usage}")
endif()
if(DEFINED ENGINE AND DEFINED BENCH_OUTPUT)
  message(FATAL_ERROR "give ENGINE or BENCH_OUTPUT, not both\n${usage}")
endif()
if(NOT DEFINED ENGINE AND NOT DEFINED BENCH_OUTPUT)
  message(FATAL_ERROR "give ENGINE or BENCH_OUTPUT\n${usage}")
endif()

if(NOT EXISTS "${SIGNATURE}" OR IS_DIRECTORY "${SIGNATURE}")
  message(FATAL_ERROR "cannot read the signature file ${SIGNATURE}")
endif()
file(READ "${SIGNATURE}" signature_text)
# file(READ) drops a "\r" before "\n", so a CRLF file would read as valid. The raw bytes are read
# as hex to find it: "0d" at an even offset is a carriage return byte.
file(READ "${SIGNATURE}" signature_hex HEX)
if(signature_hex MATCHES "^(..)*0d")
  string(APPEND signature_text "\r")
endif()
nnue_parse_signature_text("${signature_text}" expected signature_error)
if(NOT signature_error STREQUAL "")
  message(FATAL_ERROR "the signature file ${SIGNATURE} ${signature_error}")
endif()

if(DEFINED ENGINE)
  if(ENGINE STREQUAL "")
    message(FATAL_ERROR "ENGINE is empty\n${usage}")
  endif()
  execute_process(
    COMMAND "${ENGINE}" bench
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
  message("${out}${err}")
  if(NOT status EQUAL 0)
    message(FATAL_ERROR "engine bench exited with status ${status}")
  endif()
  set(source "${ENGINE} bench")
else()
  if(NOT EXISTS "${BENCH_OUTPUT}" OR IS_DIRECTORY "${BENCH_OUTPUT}")
    message(FATAL_ERROR "cannot read the bench output ${BENCH_OUTPUT}")
  endif()
  file(READ "${BENCH_OUTPUT}" out)
  set(source "${BENCH_OUTPUT}")
endif()

# Standard output only: the total must be on stdout, where bench writes its deterministic part
# (D-021). The same trailing regex as check_bench_commit.cmake, so both read the output alike.
if(NOT out MATCHES "Nodes searched: ([0-9]+)\n?$")
  message(FATAL_ERROR "no 'Nodes searched:' line at the end of the bench output (${source})")
endif()
set(measured "${CMAKE_MATCH_1}")

message("bench output (${source}): ${measured}")
message("signature file (${SIGNATURE}): ${expected}")
if(NOT measured STREQUAL expected)
  message(FATAL_ERROR "bench total ${measured} differs from ${SIGNATURE} (${expected})")
endif()
message("bench total matches ${SIGNATURE}")
