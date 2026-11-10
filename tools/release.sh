#!/usr/bin/env bash
# Called by the main-branch workflow after verifying both ZIP parts.
set -euo pipefail

repo="repos/$GITHUB_REPOSITORY"
assets="$repo/releases/assets"
is_current() {
    local head
    head=$(gh api "$repo/git/ref/heads/main" --jq '.object.sha') || exit 1
    [[ "$head" == "$GITHUB_SHA" ]]
}

if ! is_current; then
    echo "A newer build is pending. Skipping publication."
    exit 0
fi

id=$(gh api "$repo/releases" --jq '.[] | select(.tag_name == "latest") | .id')
if [[ -z "$id" ]]; then
    id=$(gh api --method POST "$repo/releases" -f tag_name=latest -f name=HearSay \
        -f target_commitish="$GITHUB_SHA" -F draft=true --jq '.id')
fi

# Upload under temporary names so a failed upload leaves both current links intact.
parts=(hearsay.zip.001 hearsay.zip.002)
discard_uploads() {
    for file in "${parts[@]}"; do
        gh release delete-asset latest "$file.next" --yes || true
    done
}
for file in "${parts[@]}"; do
    ln -f "dist/$file" "dist/$file.next"
done
trap discard_uploads EXIT
gh release upload latest dist/hearsay.zip.001.next dist/hearsay.zip.002.next --clobber
release=$(gh api "$repo/releases/$id")
for i in 0 1; do
    file=${parts[i]}
    digest="sha256:$(openssl dgst -sha256 -r "dist/$file" | awk '{print $1}')"
    next[i]=$(jq -er --arg file "$file.next" --arg digest "$digest" \
        '.assets[] | select(.name == $file and .state == "uploaded" and .digest == $digest) | .id' <<< "$release")
    old[i]=$(jq -r --arg file "$file" '.assets[] | select(.name == $file) | .id' <<< "$release")
done
if ! is_current; then
    exit 0
fi

rename() {
    gh api --silent --method PATCH "$assets/$1" -f name="$2"
}

# Take both old parts out of circulation before installing either new part.
rollback() {
    for i in 0 1; do rename "${next[i]}" "${parts[i]}.next" || true; done
    for i in 0 1; do
        if [[ -n "${old[i]}" ]]; then rename "${old[i]}" "${parts[i]}" || true; fi
    done
    discard_uploads
}
trap rollback EXIT
for i in 0 1; do
    if [[ -n "${old[i]}" ]]; then rename "${old[i]}" "${parts[i]}.previous-${old[i]}"; fi
done
for i in 0 1; do rename "${next[i]}" "${parts[i]}"; done

git push --force origin "$GITHUB_SHA:refs/tags/latest"
# The tag and both verified files now match. A failed notes update must
# never roll back the downloads independently of their source revision.
trap - EXIT
for asset in "${old[@]}"; do
    if [[ -n "$asset" ]]; then gh api --method DELETE "$assets/$asset"; fi
done
gh api --silent --method PATCH "$repo/releases/$id" -F draft=false -f make_latest=true -f body='Download **hearsay.zip.001** and **hearsay.zip.002** into the same folder. Open Terminal there and run

```bash
cat hearsay.zip.001 hearsay.zip.002 | /usr/bin/tar -xf - && chmod +x hearsay
./hearsay --help
```

Apple silicon, macOS 14 or later. All three speech models are included.'
