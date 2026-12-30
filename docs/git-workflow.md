# Local Git workflow

The repository was created from the installed files. The migration-baseline tag records their original tracked contents before reorganization. There was no earlier Git history. The four older pipeline tags are parallel migration snapshots with the same installed code and different VERSION defaults. The v22.4 tag records the reorganized active code. None of the tags certifies production performance.

## Routine updates

1. Work in the current folder. Keep future implementation changes in src/khmerdub and tests. Do not duplicate the project or its assets.
2. Inspect changes with `git status --short` and `git diff`. Run the offline tests in the README.
3. Stage only the source and configuration intended for release. Check `git diff --cached` for unintended changes and private material before committing.
4. Set the new default in VERSION and update the selector table in main.py when preparing a new release. Use a new Git tag for each released revision. An older tag remains recoverable even if the active implementation changes.

The migration used a per-command local author label because Git had no configured identity. Configure your own author name and email before your first manual commit. No remote was created. Git history on this computer does not protect against drive loss.

## Inspect and restore

```powershell
git tag --list
git log --oneline --all --decorate --graph
git diff --stat migration-baseline v22.4
git status --short
```

With a clean working tree and no running jobs, switch to a frozen tag and return to main when finished.

```powershell
git switch --detach v22.3
.\.venv\Scripts\python.exe main.py --version
git switch main
```

The earlier tags restore the original voice-list locations. The migration-baseline tag predates main.py. Use that tag's original launch scripts. Leave ignored files in place. Avoid git clean with ignored-file removal because it would delete local assets and secrets.

## Optional backup

A local Git bundle includes all commits and tagged versions. It excludes ignored materials. Store a separate protected backup of the local dependencies, voice assets and credentials.
