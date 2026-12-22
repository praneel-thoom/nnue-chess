# End-to-end test of the engine binary (ctest, label fast).
#
#   cmake -DENGINE=<engine> -DMODE=session -DINPUT=<file> -P run_uci_session.cmake
#     Pipes the file to standard input. Expects exit status 0, the lines uciok and readyok, and
#     exactly one bestmove line with a move in UCI form. The input ends after `go`, which stops the
#     search, so the move may come from depth 0; only its form is checked.
#
#   cmake -DENGINE=<engine> -DMODE=bench -P run_uci_session.cmake
#     Runs `engine bench 1`. Expects exit status 0 and a "Nodes searched:" line.

if(NOT DEFINED ENGINE OR NOT DEFINED MODE)
  message(FATAL_ERROR "usage: cmake -DENGINE=... -DMODE=session|bench [-DINPUT=...] -P run_uci_session.cmake")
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
else()
  message(FATAL_ERROR "unknown MODE ${MODE}")
endif()
