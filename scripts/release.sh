#!/bin/sh
# Local release helper (make release-dry | release | tag). The next version and its
# changelog come from the squash subjects (PR titles) since the last vX.Y.Z tag.
#   release.sh --dry-run   print the next version and its changelog section
#   release.sh             bump the versions, update CHANGELOG.md, commit on release/vX.Y.Z
#   release.sh tag         tag the merged release commit, or the baseline when no tag exists
# It never pushes: it prints the push command instead.
set -eu
cd "$(git rev-parse --show-toplevel)"
nl='
'

die() { echo "release: $*" >&2; exit 1; }

# Clean tree, on main, and main is what origin has.
guard() {
    [ -z "$(git status --porcelain)" ] || die "the working tree is not clean"
    [ "$(git branch --show-current)" = main ] || die "not on main"
    git fetch --quiet origin main
    [ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ] || die "main differs from origin/main: pull first"
}

last_tag() { git describe --tags --abbrev=0 --match 'v[0-9]*' 2>/dev/null; }

# GitHub appends " (#N)" to a squash subject, after the title was checked.
strip_pr() { printf '%s\n' "$1" | sed 's/ (#[0-9]*)$//'; }

release() {
    guard
    last=$(last_tag) || die "no vX.Y.Z tag yet: run 'make tag' to create the baseline tag"
    tmp=$(mktemp)
    trap 'rm -f "$tmp"' EXIT
    breaking='' features='' fixes='' bad=''
    # Oldest first; a subject never holds a newline.
    log=$(git log --reverse --format=%s "$last..HEAD")
    while IFS= read -r full; do
        [ -n "$full" ] || continue
        subject=$(strip_pr "$full")
        case $subject in
            'Merge '* | 'fixup! '* | 'squash! '*) bad="$bad  $full$nl"; continue ;;
            'Revert '*) continue ;;  # hidden from the changelog
        esac
        printf '%s\n' "$subject" >"$tmp"
        sh .githooks/commit-msg "$tmp" 2>/dev/null || { bad="$bad  $full$nl"; continue; }
        head=${subject%%: *}           # type(scope)!
        type=${head%%[(!]*}
        scope=''
        case $head in *'('*) scope=${head#*(}; scope="${scope%%)*}: " ;; esac
        line="- $scope${subject#*: }${full#"$subject"}$nl"
        case $head in
            *!) breaking="$breaking$line" ;;
            *) case $type in
                   feat) features="$features$line" ;;
                   fix) fixes="$fixes$line" ;;
               esac ;;
        esac
    done <<EOF
$log
EOF
    [ -z "$bad" ] || die "subjects that break the convention:$nl$bad"

    version=${last#v}
    major=${version%%.*} minor=${version#*.} patch=${version##*.}
    minor=${minor%.*}
    if [ -n "$breaking" ]; then
        # Below 1.0.0 a break bumps MINOR: 1.0.0 (the /v1 freeze) is a deliberate step.
        if [ "$major" -eq 0 ]; then next=0.$((minor + 1)).0; else next=$((major + 1)).0.0; fi
    elif [ -n "$features" ]; then next=$major.$((minor + 1)).0
    elif [ -n "$fixes" ]; then next=$major.$minor.$((patch + 1))
    else echo "No release: only hidden commit types since $last."; return
    fi

    section="## $next ($(date +%Y-%m-%d))$nl"
    for group in "Breaking changes|$breaking" "Features|$features" "Bug fixes|$fixes"; do
        [ -z "${group#*|}" ] || section="$section$nl### ${group%%|*}$nl$nl${group#*|}"
    done
    printf '%s -> v%s\n\n%s' "$last" "$next" "$section"
    [ "$1" != --dry-run ] || return 0

    git switch --quiet --create "release/v$next"
    (cd backend && uv version --quiet "$next")  # pyproject.toml and uv.lock
    (cd frontend && npm version --no-git-tag-version "$next" >/dev/null)
    # Newest first, under the "# Changelog" header (the old file's first two lines).
    { printf '# Changelog\n\n%s' "$section"
      [ ! -f CHANGELOG.md ] || { echo; tail -n +3 CHANGELOG.md; }; } >"$tmp"
    cat "$tmp" >CHANGELOG.md
    git add CHANGELOG.md backend/pyproject.toml backend/uv.lock frontend/package.json frontend/package-lock.json
    git commit --quiet --message "chore(release): v$next"
    echo "Committed on release/v$next. Push it, then open the PR:"
    echo "  git push -u origin release/v$next"
}

tag() {
    guard
    current=$(cd backend && uv version --short)
    if last_tag >/dev/null; then
        subject=$(strip_pr "$(git log -1 --format=%s)")
        version=${subject#'chore(release): v'}
        [ "$version" != "$subject" ] || die "HEAD is not a merged release commit (chore(release): vX.Y.Z)"
        [ "$version" = "$current" ] || die "HEAD says v$version but backend/pyproject.toml says $current"
        message=$(awk '/^## /{n++} n==1' CHANGELOG.md)  # the newest section
    else
        # Baseline: history before it is never read, whatever its subjects.
        version=$current message="Baseline, no release notes."
    fi
    # whitespace, not git's default strip: it would drop the "## ..." lines as comments.
    git tag --annotate --cleanup=whitespace --message "$message" "v$version"
    echo "Tagged v$version. Push it:"
    echo "  git push origin v$version"
}

case ${1-} in
    '') release run ;;
    --dry-run) release --dry-run ;;
    tag) tag ;;
    *) die "usage: release.sh [--dry-run | tag]" ;;
esac
