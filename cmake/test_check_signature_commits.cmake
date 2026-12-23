# Negative tests for check_signature_commits.cmake (docs/decisions.md D-025). Builds a temporary
# git repository under WORK, makes commits that change a file named bench/signature.txt there, and
# checks each verdict. The only git calls on the project repository are read-only (its HEAD, before
# and after).
#
#   cmake -DCHECK=cmake/check_signature_commits.cmake -DWORK=<scratch dir> -DPROJECT_DIR=<source dir>
#         [-DGIT=<git>] -P test_check_signature_commits.cmake
#
# Safety, because WORK is usually inside the project's own work tree (the build directory):
# - every git call goes through repo_git() or project_head(), which set WORKING_DIRECTORY;
# - GIT_DIR and related variables are unset: if this test ran from inside a git hook they would
#   point every call at the project repository whatever the working directory. GIT_CONFIG_PARAMETERS
#   and GIT_CONFIG_COUNT are unset too, so settings passed by a parent `git -c ...` do not apply;
# - for the temporary repository, the user's and the system's git config are ignored
#   (GIT_CONFIG_GLOBAL=/dev/null, GIT_CONFIG_NOSYSTEM=1), so no template, hook path or signing
#   setting applies. The project reads run with the normal config, so a global safe.directory
#   still counts there;
# - before the first commit, the temporary repository's toplevel must be WORK/repo;
# - the project's HEAD (commit and branch) is recorded first and must be unchanged at the end. This
#   check covers HEAD only, and it does not run if an earlier step already failed the test.
#
# Prints "check_signature_commits: skipped" (matched by the test's SKIP_REGULAR_EXPRESSION) only
# when git is not installed. A git error on the project checkout fails the test.

if(NOT DEFINED CHECK OR NOT DEFINED WORK OR NOT DEFINED PROJECT_DIR)
  message(FATAL_ERROR "usage: cmake -DCHECK=<script> -DWORK=<dir> -DPROJECT_DIR=<dir> [-DGIT=<git>] -P test_check_signature_commits.cmake")
endif()
if(NOT DEFINED GIT OR GIT STREQUAL "" OR GIT MATCHES "NOTFOUND$")
  find_program(GIT git)
endif()
if(NOT GIT)
  message("check_signature_commits: skipped (git not found)")
  return()
endif()

foreach(var GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR GIT_OBJECT_DIRECTORY
            GIT_ALTERNATE_OBJECT_DIRECTORIES GIT_NAMESPACE GIT_CEILING_DIRECTORIES
            GIT_CONFIG_PARAMETERS GIT_CONFIG_COUNT)
  # Without GIT_CONFIG_COUNT, git ignores any GIT_CONFIG_KEY_<n> and GIT_CONFIG_VALUE_<n>.
  unset(ENV{${var}})
endforeach()

# Reads the project repository's HEAD commit and branch into OUT_SHA and OUT_BRANCH. Any git error
# fails the test with git's message: a broken or unreadable checkout must not pass as "unchanged"
# because two failed reads compare equal. Extra arguments are passed to `cmake -E env` to set the
# environment of the git calls (see original_env below).
function(project_head out_sha out_branch)
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env ${ARGN} "${GIT}" rev-parse --verify HEAD
    WORKING_DIRECTORY "${PROJECT_DIR}"
    OUTPUT_VARIABLE sha
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
  if(NOT status EQUAL 0 OR sha STREQUAL "")
    message(FATAL_ERROR "cannot read HEAD of the project checkout ${PROJECT_DIR} (git status ${status}): ${err}")
  endif()
  # symbolic-ref -q exits 1 on a detached HEAD (CI checks out a SHA); "detached" is then the
  # recorded state. Any other status is an error.
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env ${ARGN} "${GIT}" symbolic-ref -q HEAD
    WORKING_DIRECTORY "${PROJECT_DIR}"
    OUTPUT_VARIABLE branch
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
  if(status EQUAL 1)
    set(branch "detached")
  elseif(NOT status EQUAL 0)
    message(FATAL_ERROR "cannot read the branch of the project checkout ${PROJECT_DIR} (git status ${status}): ${err}")
  endif()
  set(${out_sha} "${sha}" PARENT_SCOPE)
  set(${out_branch} "${branch}" PARENT_SCOPE)
endfunction()

project_head(project_head_before project_branch_before)

# Isolation for the temporary repository only. The final project read gets the original state of
# both variables back through `cmake -E env`, because set(ENV{X} "") unsets X: an originally set
# but empty GIT_CONFIG_GLOBAL (git then reads no global config) would come back as unset (git
# reads ~/.gitconfig), and the two project reads would see different config.
set(original_env "")
foreach(var GIT_CONFIG_GLOBAL GIT_CONFIG_NOSYSTEM)
  if(DEFINED ENV{${var}})
    list(APPEND original_env "${var}=$ENV{${var}}")
  else()
    list(APPEND original_env "--unset=${var}")
  endif()
endforeach()
set(ENV{GIT_CONFIG_GLOBAL} "/dev/null")
set(ENV{GIT_CONFIG_NOSYSTEM} "1")

file(REMOVE_RECURSE "${WORK}")
set(repo "${WORK}/repo")
file(MAKE_DIRECTORY "${repo}/bench")
file(REAL_PATH "${repo}" repo)

# Every call on the temporary repository. Fails the test on a non-zero exit.
function(repo_git out_var)
  execute_process(
    COMMAND "${GIT}" -c user.name=test -c user.email=test@example.invalid -c commit.gpgsign=false
            ${ARGN}
    WORKING_DIRECTORY "${repo}"
    OUTPUT_VARIABLE out
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
  if(NOT status EQUAL 0)
    string(REPLACE ";" " " cmd "${ARGN}")
    message(FATAL_ERROR "git ${cmd} failed in ${repo}: ${err}")
  endif()
  set(${out_var} "${out}" PARENT_SCOPE)
endfunction()

repo_git(ignored -c init.defaultBranch=main init -q)
repo_git(toplevel rev-parse --show-toplevel)
file(REAL_PATH "${toplevel}" toplevel)
if(NOT toplevel STREQUAL repo)
  message(FATAL_ERROR "the temporary repository's toplevel is ${toplevel}, expected ${repo}; refusing to commit")
endif()

# Writes the message to a file outside the repository and commits everything in the work tree.
# --cleanup=verbatim keeps the message byte for byte (the default strips trailing whitespace,
# which would remove the "\r" of the CRLF case).
# Sets OUT_VAR to the new commit's SHA.
function(commit out_var message_text)
  file(WRITE "${WORK}/message.txt" "${message_text}")
  repo_git(ignored add -A)
  repo_git(ignored commit -q --allow-empty --cleanup=verbatim -F "${WORK}/message.txt")
  repo_git(sha rev-parse HEAD)
  set(${out_var} "${sha}" PARENT_SCOPE)
endfunction()

function(set_signature text)
  file(WRITE "${repo}/bench/signature.txt" "${text}")
endfunction()

set(failed 0)

function(run_case name expect regex base head)
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -DBASE=${base} -DHEAD=${head} -DREPO=${repo} -DGIT=${GIT} -P "${CHECK}"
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

# A linear history; each case checks the range from one commit to the next.
set_signature("100\n")
file(WRITE "${repo}/README" "temporary repository for check_signature_commits\n")
commit(c0 "init\n\nBench: 100\n")
set_signature("101\n")
commit(c1 "change with the line\n\nBench: 101\n")
set_signature("102\n")
commit(c2 "change without the line\n")
set_signature("103\n")
commit(c3 "change with another value\n\nBench: 999\n")
set_signature("104\n")
commit(c4 "change with two values on consecutive lines\n\nBench: 104\nBench: 105\n")
set_signature("105\n")
file(WRITE "${repo}/other" "x\n")
commit(c4b "the same value twice is one value\n\nBench: 105\nBench: 105\n")
file(REMOVE "${repo}/bench/signature.txt")
commit(c5 "delete the signature\n\nBench: 104\n")
set_signature("106\n")
commit(c6 "add it back\n\nBench: 106\n")
file(WRITE "${repo}/other" "y\n")
commit(c7 "unrelated change, no line\n")
set_signature("107 \n")
commit(c8 "badly formatted file\n\nBench: 107\n")
set_signature("108\n")
commit(c9 "CRLF Bench line\n\nBench: 108\r\n")
set_signature("109\r\n")
commit(c10 "CRLF signature file\n\nBench: 109\n")
set_signature("112\n")
commit(c11 "Bench text that is not a line of its own\n\n  Bench: 112\nsee the old Bench: 112 value\n")

run_case(matching_line PASS "sets bench/signature.txt to 101, message states it: ok" ${c0} ${c1})
run_case(missing_line FAIL "sets bench/signature.txt to 102 but its message has no line 'Bench: 102'"
         ${c1} ${c2})
run_case(other_value FAIL "sets bench/signature.txt to 103 but its message states 'Bench: 999'" ${c2}
         ${c3})
run_case(two_values FAIL "states several values: 104, 105" ${c3} ${c4})
run_case(repeated_value PASS "sets bench/signature.txt to 105, message states it: ok" ${c4} ${c4b})
run_case(deleted FAIL "deletes bench/signature.txt" ${c4b} ${c5})
run_case(unrelated_commit PASS "no commit in the range changes bench/signature.txt" ${c6} ${c7})
run_case(bad_format FAIL "one line of digits" ${c7} ${c8})
# CMake's execute_process turns "\r\n" into "\n", so the check cannot see a CRLF message line. The
# value is stated, so it passes (documented in check_signature_commits.cmake).
run_case(crlf_line PASS "sets bench/signature.txt to 108, message states it: ok" ${c8} ${c9})
run_case(crlf_file FAIL "carriage return" ${c9} ${c10})
# Only a line that is exactly "Bench: <digits>" states a value; indented or mid-line text does not.
run_case(not_a_line FAIL "sets bench/signature.txt to 112 but its message has no line" ${c10} ${c11})
# A multi-commit range: c1 is fine, c2 is not, and the failure must name c2.
string(SUBSTRING "${c2}" 0 7 c2_short)
run_case(range_reports_bad_commit FAIL "${c2_short}[0-9a-f]* sets bench/signature.txt to 102" ${c0}
         ${c2})
run_case(range_all_good PASS "commits in range: 2" ${c5} ${c7})

# A merge: the side branch changes the file with its line, the merge commit's message has none.
# The merge commit is skipped; the side commit is checked. The merge commit is built with
# commit-tree from the side commit's tree, on the temporary repository only.
repo_git(ignored checkout -q -b side ${c7})
set_signature("110\n")
commit(s1 "side change\n\nBench: 110\n")
repo_git(ignored checkout -q main)
repo_git(ignored reset -q --hard ${c7})
file(WRITE "${repo}/other" "z\n")
commit(m1 "main change, no line\n")
repo_git(merge_tree rev-parse ${s1}^{tree})
repo_git(merge commit-tree ${merge_tree} -p ${m1} -p ${s1} -m "Merge side")
run_case(merge_skipped PASS "sets bench/signature.txt to 110, message states it: ok" ${c7} ${merge})

# History simplification: a side branch sets the file without a line, then sets it back, and the
# merge equals the first parent for the file. Without --full-history, rev-list follows only the
# first parent and hides the bad side commit.
repo_git(ignored checkout -q -b side2 ${merge})
set_signature("111\n")
commit(t1 "side change without the line\n")
set_signature("110\n")
commit(t2 "side change back\n\nBench: 110\n")
repo_git(ignored checkout -q main)
repo_git(ignored reset -q --hard ${merge})
file(WRITE "${repo}/other" "w\n")
commit(m2 "main change, no line\n")
repo_git(merge2_tree rev-parse ${m2}^{tree})
repo_git(merge2 commit-tree ${merge2_tree} -p ${m2} -p ${t2} -m "Merge side2")
string(SUBSTRING "${t1}" 0 7 t1_short)
run_case(full_history FAIL "${t1_short}[0-9a-f]* sets bench/signature.txt to 111 but its message has no line"
         ${merge} ${merge2})

# Wiring errors must fail, never pass with "no commit changes the file".
run_case(empty_base FAIL "BASE is empty" "" ${c1})
run_case(empty_head FAIL "HEAD is empty" ${c0} "")
run_case(unknown_base FAIL "BASE '0000000000000000000000000000000000000000' is not a commit"
         0000000000000000000000000000000000000000 ${c1})
run_case(empty_range FAIL "no commits in" ${c1} ${c1})

project_head(project_head_after project_branch_after ${original_env})
if(NOT project_head_after STREQUAL project_head_before OR NOT project_branch_after STREQUAL
                                                          project_branch_before)
  message(FATAL_ERROR "the project repository's HEAD changed: ${project_branch_before} ${project_head_before} -> ${project_branch_after} ${project_head_after}")
endif()
message("ok   project HEAD unchanged (${project_branch_before} ${project_head_before})")

if(failed)
  message(FATAL_ERROR "check_signature_commits.cmake did not behave as expected in the cases above")
endif()
message("all check_signature_commits cases behave as expected")
