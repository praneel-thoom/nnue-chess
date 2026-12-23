# Checks that every commit changing bench/signature.txt states the new value (spec INV-I2, docs/
# decisions.md D-025). Used by the CI job bench-signature on pull requests (BASE = the base branch
# SHA, HEAD = the head SHA) and on pushes to main (BASE = the SHA before the push), and runnable
# locally:
#
#   cmake -DBASE=<rev> -DHEAD=<rev> [-DREPO=<dir>] [-DGIT=<git>] -P cmake/check_signature_commits.cmake
#
# Range: merge-base(BASE, HEAD)..HEAD. Each non-merge commit in it that changes the file must leave
# the file in the format of bench_signature_format.cmake and carry exactly one value on lines
# "Bench: <digits>" in its message, equal to the file. Deleting the file fails.
#
# The script never passes on an empty or unreadable range: a wrong BASE or HEAD expression in the
# workflow, or a shallow checkout, would otherwise find "no commit changes the file" and pass on
# every pull request without checking anything.

include("${CMAKE_CURRENT_LIST_DIR}/bench_signature_format.cmake")

set(usage "usage: cmake -DBASE=<rev> -DHEAD=<rev> [-DREPO=<dir>] [-DGIT=<git>] -P check_signature_commits.cmake")
if(NOT DEFINED BASE OR BASE STREQUAL "")
  message(FATAL_ERROR "BASE is empty\n${usage}")
endif()
if(NOT DEFINED HEAD OR HEAD STREQUAL "")
  message(FATAL_ERROR "HEAD is empty\n${usage}")
endif()
if(NOT DEFINED REPO OR REPO STREQUAL "")
  set(REPO ".")
endif()
get_filename_component(REPO "${REPO}" ABSOLUTE)
if(NOT DEFINED GIT OR GIT STREQUAL "")
  find_program(GIT git)
  if(NOT GIT)
    message(FATAL_ERROR "git not found")
  endif()
endif()
set(path "bench/signature.txt")

# Runs git in REPO and stores standard output in OUT_VAR; fails the script on a non-zero exit.
# Every git call in this script goes through here, so none can run in another directory.
function(git_or_fail out_var)
  execute_process(
    COMMAND "${GIT}" ${ARGN}
    WORKING_DIRECTORY "${REPO}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
  if(NOT status EQUAL 0)
    string(REPLACE ";" " " cmd "${ARGN}")
    message(FATAL_ERROR "git ${cmd} failed (status ${status}) in ${REPO}: ${err}")
  endif()
  set(${out_var} "${out}" PARENT_SCOPE)
endfunction()

# Resolves REV to a full commit SHA, failing with a message naming WHAT if it does not resolve.
function(resolve_commit what rev out_var)
  execute_process(
    COMMAND "${GIT}" rev-parse --verify --quiet "${rev}^{commit}"
    WORKING_DIRECTORY "${REPO}"
    OUTPUT_VARIABLE sha
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE status)
  if(NOT status EQUAL 0 OR sha STREQUAL "")
    message(FATAL_ERROR "${what} '${rev}' is not a commit in ${REPO} (shallow checkout, or a wrong SHA?)")
  endif()
  set(${out_var} "${sha}" PARENT_SCOPE)
endfunction()

resolve_commit(BASE "${BASE}" base_sha)
resolve_commit(HEAD "${HEAD}" head_sha)
git_or_fail(merge_base merge-base "${base_sha}" "${head_sha}")
string(STRIP "${merge_base}" merge_base)

git_or_fail(count rev-list --count "${merge_base}..${head_sha}")
string(STRIP "${count}" count)
message("merge base ${merge_base}")
message("head ${head_sha}")
message("commits in range: ${count}")
if(count EQUAL 0)
  message(FATAL_ERROR "no commits in ${merge_base}..${head_sha}; a pull request or push always has at least one, so BASE or HEAD is wrong")
endif()
git_or_fail(oneline log --no-decorate "--format=%h %s" "${merge_base}..${head_sha}")
message("${oneline}")

# --full-history: default history simplification can drop a commit that changed the file on one
# side of a merge when the merge result equals the other parent. --no-merges: a merge commit's
# changes come from commits checked in their own right, and its message is written by git or GitHub.
git_or_fail(changed rev-list --reverse --no-merges --full-history "${merge_base}..${head_sha}" -- "${path}")
string(STRIP "${changed}" changed)
if(changed STREQUAL "")
  message("no commit in the range changes ${path}")
  return()
endif()
string(REPLACE "\n" ";" changed "${changed}")

set(failures "")
foreach(commit IN LISTS changed)
  git_or_fail(short rev-parse --short "${commit}")
  string(STRIP "${short}" short)
  execute_process(
    COMMAND "${GIT}" cat-file -e "${commit}:${path}"
    WORKING_DIRECTORY "${REPO}"
    RESULT_VARIABLE exists_status
    ERROR_QUIET)
  if(NOT exists_status EQUAL 0)
    list(APPEND failures "${short} deletes ${path}")
    continue()
  endif()
  git_or_fail(text show "${commit}:${path}")
  # execute_process turns "\r\n" into "\n", so a CRLF file would read as valid. The blob's byte
  # size gives it away: it is larger than the text that arrived.
  git_or_fail(size cat-file -s "${commit}:${path}")
  string(STRIP "${size}" size)
  string(LENGTH "${text}" length)
  if(NOT size EQUAL length)
    string(APPEND text "\r")
  endif()
  nnue_parse_signature_text("${text}" value text_error)
  if(NOT text_error STREQUAL "")
    list(APPEND failures "${short}: ${path} ${text_error}")
    continue()
  endif()

  # Each line becomes "\n<line>\n" by doubling the newlines, so that consecutive "Bench:" lines do
  # not share a delimiter and a MATCHALL finds every one of them. execute_process has already turned
  # any "\r\n" into "\n", so a "Bench:" line with a CRLF ending counts as stated.
  git_or_fail(body log -1 --format=%B "${commit}")
  string(REPLACE "\n" "\n\n" spaced "\n${body}\n")
  string(REGEX MATCHALL "\nBench: [0-9]+\n" lines "${spaced}")
  set(values "")
  foreach(line IN LISTS lines)
    string(REGEX REPLACE "[^0-9]" "" v "${line}")
    list(APPEND values "${v}")
  endforeach()
  list(REMOVE_DUPLICATES values)
  list(LENGTH values n)
  if(n EQUAL 0)
    list(APPEND failures "${short} sets ${path} to ${value} but its message has no line 'Bench: ${value}'")
  elseif(n GREATER 1)
    string(REPLACE ";" ", " shown "${values}")
    list(APPEND failures "${short} sets ${path} to ${value} but its message states several values: ${shown}")
  elseif(NOT values STREQUAL value)
    list(APPEND failures "${short} sets ${path} to ${value} but its message states 'Bench: ${values}'")
  else()
    message("${short} sets ${path} to ${value}, message states it: ok")
  endif()
endforeach()

if(failures)
  string(REPLACE ";" "\n" shown "${failures}")
  message(FATAL_ERROR "${shown}")
endif()
message("every commit that changes ${path} states its value")
