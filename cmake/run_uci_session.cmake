# End-to-end test of the engine binary (ctest, label fast).
#
#   cmake -DENGINE=<engine> -DMODE=session -DINPUT=<file> -P run_uci_session.cmake
#     Pipes the file to standard input. Expects exit status 0, the lines uciok and readyok, and
#     exactly one bestmove line with a move in UCI form. The input ends after `go`, which stops the
#     search, so the move may come from depth 0; only its form is checked.
#
#   cmake -DENGINE=<engine> -DMODE=bench -P run_uci_session.cmake
#     Runs `engine bench 1`. Expects exit status 0 and a "Nodes searched:" line.
#
#   cmake -DENGINE=<engine> -DMODE=datagen -DWORK=<scratch dir> -P run_uci_session.cmake
#     Runs a two-game `engine datagen` in WORK (emptied first). Expects exit status 0, a shard whose
#     size is a positive multiple of 32, a journal and run.json; then the same command again (exit
#     1: the directory holds a run), with --resume (exit 0, shard unchanged), and `engine datagen`
#     with no options (exit 1 and the usage text).

if(NOT DEFINED ENGINE OR NOT DEFINED MODE)
  message(FATAL_ERROR "usage: cmake -DENGINE=... -DMODE=session|bench|datagen [-DINPUT=...] [-DWORK=...] -P run_uci_session.cmake")
endif()

if(MODE STREQUAL "session")
  execute_process(
    COMMAND "${ENGINE}"
    INPUT_FILE "${INPUT}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status
    TIMEOUT 120)
  message("${out}")
  if(NOT status EQUAL 0)
    message(FATAL_ERROR "exit status ${status}, expected 0: ${err}")
  endif()
  foreach(expected uciok readyok)
    if(NOT out MATCHES "(^|\n)${expected}\n")
      message(FATAL_ERROR "no line '${expected}'")
    endif()
  endforeach()
  string(REGEX MATCHALL "(^|\n)bestmove [^\n]*" bestmoves "${out}")
  list(LENGTH bestmoves count)
  if(NOT count EQUAL 1)
    message(FATAL_ERROR "${count} bestmove lines, expected 1")
  endif()
  if(NOT out MATCHES "(^|\n)bestmove [a-h][1-8][a-h][1-8][qrbn]?\n")
    message(FATAL_ERROR "the bestmove line has no move in UCI form")
  endif()
elseif(MODE STREQUAL "bench")
  execute_process(
    COMMAND "${ENGINE}" bench 1
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status
    TIMEOUT 120)
  message("${out}")
  if(NOT status EQUAL 0)
    message(FATAL_ERROR "exit status ${status}, expected 0: ${err}")
  endif()
  if(NOT out MATCHES "(^|\n)Nodes searched: [0-9]+\n")
    message(FATAL_ERROR "no 'Nodes searched:' line")
  endif()
elseif(MODE STREQUAL "datagen")
  file(REMOVE_RECURSE "${WORK}")
  file(MAKE_DIRECTORY "${WORK}")
  file(WRITE "${WORK}/BUILD_INFO"
       "commit: test\nconfigure: test\ncompiler: test\ncompiler_version: test\nbinary_sha256: test\n")
  set(args
      datagen --dir "${WORK}/run" --seed 1 --games 2 --threads 2 --nodes 200 --depth 64
      --random-plies 8 --balance-bound 300 --opening-attempts 10 --max-fullmove 254
      --win-score 1000 --win-plies 4 --win-enforce 0 --min-ply 8 --hash 1
      --shard-records 1000 --journal-games 1 --journal-seconds 60 --disk-floor-mb 1
      --build-info "${WORK}/BUILD_INFO")
  execute_process(COMMAND "${ENGINE}" ${args} ERROR_VARIABLE err RESULT_VARIABLE status TIMEOUT 120)
  message("${err}")
  if(NOT status EQUAL 0)
    message(FATAL_ERROR "exit status ${status}, expected 0")
  endif()
  set(shard "${WORK}/run/shard-0000.bin")
  foreach(file "${shard}" "${WORK}/run/journal" "${WORK}/run/run.json")
    if(NOT EXISTS "${file}")
      message(FATAL_ERROR "no ${file}")
    endif()
  endforeach()
  file(SIZE "${shard}" size)
  math(EXPR rest "${size} % 32")
  if(size EQUAL 0 OR NOT rest EQUAL 0)
    message(FATAL_ERROR "shard size ${size} is not a positive multiple of 32")
  endif()
  file(SHA256 "${shard}" before)

  execute_process(COMMAND "${ENGINE}" ${args} ERROR_VARIABLE err RESULT_VARIABLE status TIMEOUT 120)
  if(NOT status EQUAL 1)
    message(FATAL_ERROR "second run in the same directory: exit status ${status}, expected 1: ${err}")
  endif()
  execute_process(COMMAND "${ENGINE}" ${args} --resume ERROR_VARIABLE err RESULT_VARIABLE status
                  TIMEOUT 120)
  file(SHA256 "${shard}" after)
  if(NOT status EQUAL 0 OR NOT before STREQUAL after)
    message(FATAL_ERROR "resume of a complete run: exit status ${status}, or the shard changed: ${err}")
  endif()
  execute_process(COMMAND "${ENGINE}" datagen ERROR_VARIABLE err RESULT_VARIABLE status TIMEOUT 120)
  if(NOT status EQUAL 1 OR NOT err MATCHES "usage: engine datagen")
    message(FATAL_ERROR "datagen with no options: exit status ${status}, expected 1 and usage: ${err}")
  endif()
  file(REMOVE_RECURSE "${WORK}")
else()
  message(FATAL_ERROR "unknown MODE ${MODE}")
endif()
