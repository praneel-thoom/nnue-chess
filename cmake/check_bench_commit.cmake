# Compares the bench total with the "Bench: <total>" line of a commit message (docs/decisions.md
# D-021). Used by the CI job bench-signature on every build, and runnable locally:
#
#   cmake -DENGINE=build/engine [-DCOMMIT=<rev>] -P cmake/check_bench_commit.cmake
#
# Runs `ENGINE bench`, prints its full output, and fails if the output has no "Nodes searched:"
# line, if the message of COMMIT (default HEAD) has no "Bench:" line or more than one value, or if
# the values differ.

if(NOT DEFINED ENGINE)
  message(FATAL_ERROR "usage: cmake -DENGINE=<engine> [-DCOMMIT=<rev>] -P check_bench_commit.cmake")
endif()
if(NOT DEFINED COMMIT)
  set(COMMIT HEAD)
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
if(NOT out MATCHES "Nodes searched: ([0-9]+)\n?$")
  message(FATAL_ERROR "no 'Nodes searched:' line at the end of the bench output")
endif()
set(measured "${CMAKE_MATCH_1}")

execute_process(
  COMMAND git log -1 --format=%B "${COMMIT}"
  OUTPUT_VARIABLE body
  RESULT_VARIABLE git_status)
if(NOT git_status EQUAL 0)
  message(FATAL_ERROR "cannot read the message of ${COMMIT}")
endif()
execute_process(COMMAND git rev-parse "${COMMIT}" OUTPUT_VARIABLE sha OUTPUT_STRIP_TRAILING_WHITESPACE)

# A line of its own, "Bench: <digits>", anywhere in the message. execute_process turns "\r\n" into
# "\n", so a line with a CRLF ending matches like any other (docs/decisions.md D-025).
string(REGEX MATCHALL "(^|\n)Bench: [0-9]+(\n|$)" lines "${body}")
set(values "")
foreach(line IN LISTS lines)
  string(REGEX REPLACE "[^0-9]" "" value "${line}")
  list(APPEND values "${value}")
endforeach()
list(REMOVE_DUPLICATES values)
list(LENGTH values count)

message("commit ${sha}")
message("bench output: ${measured}")
if(count EQUAL 0)
  message(FATAL_ERROR "the commit message has no line 'Bench: <total>'; expected 'Bench: ${measured}'")
endif()
if(count GREATER 1)
  message(FATAL_ERROR "the commit message states several bench values: ${values}")
endif()
message("commit message: ${values}")
if(NOT values STREQUAL measured)
  message(FATAL_ERROR "bench total ${measured} differs from the commit message's ${values}")
endif()
message("bench total matches the commit message")
