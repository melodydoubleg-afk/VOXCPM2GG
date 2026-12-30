# VOXCPM2

One private Git repository for Khmer movie dubbing. Use `develop` for changes and `main` for accepted releases. Run these PowerShell commands from the project root.

```powershell
.\.venv\Scripts\python.exe main.py --version
.\.venv\Scripts\python.exe main.py --list
.\.venv\Scripts\python.exe main.py --pipeline-help
.\.venv\Scripts\python.exe main.py --movie "D:\Movies\film.mp4" --duration 300
```

The last command starts a live run and can incur Gemini charges. The default is V22004. To compare an older implementation, supply its tag as the pipeline option.

```powershell
.\.venv\Scripts\python.exe main.py --pipeline v22.2-original-plus-r2 --movie "D:\Movies\film.mp4" --duration 300
```

| Selector | Implementation |
|---|---|
| v22.2-original | V22.2 Original |
| v22.2-original-plus-r2 | V22.2 Original Plus R2 |
| v22.2-turbo-r2 | V22.2 Turbo Refined R2 |
| v22.3 | V22003 |
| v22.4 | V22004 |

Each command launches its pipeline in a fresh process to isolate runtime hooks. Selectors run the installed source. For a frozen snapshot, see [Git workflow](docs/git-workflow.md).

## Project layout

- [main.py](main.py) routes commands. [VERSION](VERSION) selects the default.
- [src/khmerdub](src/khmerdub) contains active orchestration, casting, translation, audio, review, worker and API code. Edit these modules for future updates. The V22004 root scripts are compatibility entry points.
- [config/selected_voices.json](config/selected_voices.json) identifies the approved list. [config/voice_library.json](config/voice_library.json) holds the 34 profiles. Casting verifies its byte checksum and preserves alternate recording families. The movie ID records provenance.
- Earlier versions and shared modules retain their original paths for integrity checking and existing launchers.
- Local models, reference recordings, branding, credentials, machine configuration, production lock backups and rendered media stay on this PC. Git stores the source and manifests. A fresh clone requires these local dependencies before dubbing.
- Existing run directories under KhmerDub_Output remain separate to prevent cache and output collisions.

## Offline checks

```powershell
.\.venv\Scripts\python.exe -B -m unittest tests.test_project
.\.venv\Scripts\python.exe -B -m unittest test_V22004
.\.venv\Scripts\python.exe -B -m unittest test_V22003 test_turbo222_r2
```

The V22004 tests use the local voice bank and saved five-minute replay fixtures. API tests simulate requests. Offline tests do not establish live dubbing quality or subscription status.
## Privacy checks

The workspace keeps credentials, models, recordings, exports and reference media local. The shared voice configuration contains roles and age preferences. Keep the GitHub repository private. Use PlusKey.cmd on a trusted Windows machine for V22004 and never paste keys into tracked files.

Enable the guard for each clone with `git config --local core.hooksPath .githooks`. Run `python -I -B tools/check_repository.py --history` for a full scan. The pre-commit hook scans staged contents and the pre-push hook scans reachable history. Both checks reject known key values, common credential patterns, profile paths, binary files and files over 10 MiB. Pattern checks cannot identify every sensitive string. Review changes manually too.

The release tags were sanitized before publication. Their IDs differ from the original local migration. Use the sanitized tags for rollbacks. No local recovery bundle should be committed or pushed. The legacy film-specific r2film.py helper takes its source path from VOXCPM2_R2_MOVIE.
