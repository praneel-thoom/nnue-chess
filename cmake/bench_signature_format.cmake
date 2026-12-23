# Format rule for bench/signature.txt (docs/decisions.md D-025), shared by check_bench_signature.cmake
# and check_signature_commits.cmake.
#
# The file holds the bench total as digits on one line, with or without a final "\n". Anything
# else is rejected rather than trimmed: a stray space, a second line or a CRLF ending usually
# means a hand edit went wrong, and accepting it silently would let a damaged file pass review.

# Sets OUT_ERROR to "" when TEXT is a valid signature file, otherwise to a short description of the
# problem. Sets OUT_VALUE to the digits when valid.
function(nnue_parse_signature_text text out_value out_error)
  set(value "")
  if(text STREQUAL "")
    set(error "is empty")
  elseif(text MATCHES "\r")
    # Checked before the digit rule so that a CRLF file gets its own message.
    set(error "contains a carriage return (CRLF line ending); use LF")
  elseif(NOT text MATCHES "^[0-9]+\n?$")
    set(error "must hold one line of digits and nothing else (no spaces, no second line)")
  else()
    set(error "")
    string(REGEX MATCH "^[0-9]+" value "${text}")
  endif()
  set(${out_value} "${value}" PARENT_SCOPE)
  set(${out_error} "${error}" PARENT_SCOPE)
endfunction()
