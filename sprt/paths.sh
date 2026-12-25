# shellcheck shell=bash
# Sourced by sprt/run.sh and sprt/compliance.sh: paths written into a record. The repository's
# absolute path becomes repository-relative ("." for the repository itself) and any other path
# under the home directory starts with "~", so a stored record does not name the home directory.
# Only the text written changes; the commands that run keep their paths.
#
# replace FROM TO: every FROM in the caller's s becomes TO, both taken literally.
replace() {
  local from=$1 to=$2
  s=${s//"$from"/$to}
}

# shown TEXT: TEXT with those rewrites. Needs REPO; uses HOME when it is set and not "/".
# Only whole paths are rewritten: one that starts at the beginning, after a space or after "=", and
# ends at "/", a space or the end. So "<repo>-runs" is not the repository, and neither is a path
# that only contains it after another prefix ("/mnt<repo>"). A path that printf %q has escaped (one
# with a space, say) no longer matches and is left as it is. Written for bash 3.2 (macOS).
shown() {
  local s=" $1 "
  # The text is padded with spaces so the first and last paths have a boundary too. Patterns and
  # replacements are held in variables: bash 3.2 reads a "/" inside a quoted pattern as the end of
  # the pattern. The repository goes first, to the end, so none of its paths is left for the home
  # rewrite.
  [[ -z "${REPO:-}" ]] || rewrite "$REPO" "."
  [[ -z "${HOME:-}" || "$HOME" == "/" ]] || rewrite "$HOME" "~"
  s=${s# }
  printf '%s' "${s% }"
}

# rewrite ROOT NAME: in the caller's s, every whole path ROOT becomes NAME and ROOT/x becomes x
# (for "~", ~/x). Repeated until nothing changes: two paths that share one space cannot both
# match in one pass.
rewrite() {
  local root=${1%/} name=$2 before p under
  [[ "$name" == "." ]] && under="" || under="$name/"
  while :; do
    before=$s
    for p in " " "="; do
      replace "$p$root/ " "$p$name "
      replace "$p$root/" "$p$under"
      replace "$p$root " "$p$name "
    done
    [[ "$s" == "$before" ]] && break
  done
}
