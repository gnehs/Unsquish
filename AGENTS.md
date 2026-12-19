# Agent notes

## Releasing

A release's change list is written by hand, not generated: commits land on `main` without pull
requests, and their subjects are written for this repository, not for people downloading the app.

Before tagging a version:

1. Read every commit since the previous stable tag, bodies included:
   `git log --format='--- %h %s%n%b' <previous-tag>..HEAD`.
2. Write `docs/releases/<version>.md`, in English, starting with `### What's changed`
   (`### What's new` for a first release). List what someone using the app or `relayvsr` will
   notice: new features, fixes, speed, removals. Leave out CI, docs, tests and refactors unless
   they change what ships, such as the disk image's size. Lead with the change, bold its name, and
   give numbers the commits measured. Name a removed feature under **Removed:**.
3. Show the user the text and commit it once they agree, then tag that commit.

`.github/workflows/release.yml` fails a tag build without its file, and puts the file above the
download section of the GitHub release. See the earlier files in `docs/releases` for the style.
