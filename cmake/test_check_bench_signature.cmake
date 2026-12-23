# Negative tests for check_bench_signature.cmake (docs/decisions.md D-025): each case must pass or
# fail with the expected message. They prove the check can fail; a later edit that makes the
# script always pass breaks this test. No real engine runs here.
#
#   cmake -DCHECK=cmake/check_bench_signature.cmake -DWORK=<scratch dir> -P test_check_bench_signature.cmake

if(NOT DEFINED CHECK OR NOT DEFINED WORK)
  message(FATAL_ERROR "usage: cmake -DCHECK=<check script> -DWORK=<scratch dir> -P test_check_bench_signature.cmake")
endif()
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")

set(failed 0)

# Runs the check with the given -D arguments. EXPECT is PASS or FAIL; REGEX must match the combined
# output (the check prints to standard error, as message() does).
function(run_case name expect regex)
  execute_process(
    COMMAND "${CMAKE_COMMAND}" ${ARGN} -P "${CHECK}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
  # CMake wraps FATAL_ERROR text over indented lines; collapse whitespace before matching.
  string(REGEX REPLACE "[ \n]+" " " all "${out}${err}")
  set(ok TRUE)
  if(expect STREQUAL "PASS" AND NOT status EQUAL 0)
    set(ok FALSE)
  elseif(expect STREQUAL "FAIL" AND status EQUAL 0)
    set(ok FALSE)
  endif()
  if(NOT all MATCHES "${regex}")
    set(ok FALSE)
  endif()
  if(ok)
    message("ok   ${name}")
  else()
    message("FAIL ${name}: expected ${expect} matching '${regex}', got status ${status}:\n${all}")
    set(failed 1 PARENT_SCOPE)
  endif()
endfunction()

function(write name content)
  file(WRITE "${WORK}/${name}" "${content}")
endfunction()

# A fake engine: a shell script that prints STDOUT_TEXT on standard output, STDERR_TEXT on standard
# error, and exits with STATUS.
function(fake_engine name stdout_text stderr_text status)
  file(WRITE "${WORK}/${name}"
       "#!/bin/sh\nprintf '%s' '${stdout_text}'\nprintf '%s' '${stderr_text}' >&2\nexit ${status}\n")
  file(CHMOD "${WORK}/${name}" FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)
endfunction()

set(good_output "pos 1 nodes 5\nNodes searched: 13545962\n")
write(out_good.txt "${good_output}")
write(out_other.txt "pos 1 nodes 5\nNodes searched: 13545963\n")
write(out_no_total.txt "pos 1 nodes 5\n")
write(out_trailing_line.txt "pos 1 nodes 5\nNodes searched: 13545962\nextra line\n")
write(sig_good.txt "13545962\n")
write(sig_no_newline.txt "13545962")
write(sig_off_by_one.txt "13545963\n")
write(sig_empty.txt "")
write(sig_two_lines.txt "13545962\n13545962\n")
write(sig_trailing_space.txt "13545962 \n")
write(sig_crlf.txt "13545962\r\n")
write(sig_letters.txt "1354596x\n")

set(S "-DSIGNATURE=${WORK}")
set(O "-DBENCH_OUTPUT=${WORK}")

run_case(match PASS "bench total matches" ${S}/sig_good.txt ${O}/out_good.txt)
run_case(no_final_newline PASS "bench total matches" ${S}/sig_no_newline.txt ${O}/out_good.txt)
run_case(off_by_one FAIL "bench total 13545962 differs from [^ ]*sig_off_by_one.txt \\(13545963\\)" ${S}/sig_off_by_one.txt
         ${O}/out_good.txt)
run_case(output_differs FAIL "bench total 13545963 differs" ${S}/sig_good.txt ${O}/out_other.txt)
run_case(missing_file FAIL "cannot read the signature file" ${S}/does_not_exist.txt ${O}/out_good.txt)
run_case(empty FAIL "is empty" ${S}/sig_empty.txt ${O}/out_good.txt)
run_case(two_lines FAIL "one line of digits" ${S}/sig_two_lines.txt ${O}/out_good.txt)
run_case(trailing_space FAIL "one line of digits" ${S}/sig_trailing_space.txt ${O}/out_good.txt)
run_case(crlf FAIL "carriage return" ${S}/sig_crlf.txt ${O}/out_good.txt)
run_case(letters FAIL "one line of digits" ${S}/sig_letters.txt ${O}/out_good.txt)
run_case(no_total FAIL "no 'Nodes searched:' line" ${S}/sig_good.txt ${O}/out_no_total.txt)
# The total must be the last line; a line after it means the output is not bench's.
run_case(trailing_line FAIL "no 'Nodes searched:' line" ${S}/sig_good.txt ${O}/out_trailing_line.txt)
run_case(missing_output FAIL "cannot read the bench output" ${S}/sig_good.txt ${O}/does_not_exist.txt)
run_case(both_modes FAIL "not both" ${S}/sig_good.txt ${O}/out_good.txt -DENGINE=${WORK}/engine_good)
run_case(neither_mode FAIL "give ENGINE or BENCH_OUTPUT" ${S}/sig_good.txt)
run_case(no_signature FAIL "SIGNATURE is not set" ${O}/out_good.txt)

# ENGINE mode, through fake engines.
fake_engine(engine_good "pos 1 nodes 5\nNodes searched: 13545962\n" "time 1 ms\n" 0)
fake_engine(engine_status "pos 1 nodes 5\nNodes searched: 13545962\n" "" 3)
fake_engine(engine_stderr_only "" "Nodes searched: 13545962\n" 0)
run_case(engine_match PASS "bench total matches" ${S}/sig_good.txt -DENGINE=${WORK}/engine_good)
run_case(engine_status FAIL "exited with status 3" ${S}/sig_good.txt -DENGINE=${WORK}/engine_status)
run_case(engine_stderr_only FAIL "no 'Nodes searched:' line" ${S}/sig_good.txt
         -DENGINE=${WORK}/engine_stderr_only)
run_case(engine_empty FAIL "ENGINE is empty" ${S}/sig_good.txt -DENGINE=)

if(failed)
  message(FATAL_ERROR "check_bench_signature.cmake did not behave as expected in the cases above")
endif()
message("all check_bench_signature cases behave as expected")
