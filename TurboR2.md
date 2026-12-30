# V22.2 Turbo Refined R2

From the VOXCPM2 directory, run a new movie or segment in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B -u run_turbo_r2.py --movie "C:\Videos\movie.mp4" --start 0 --duration 1500
```

Use seconds for start and duration. For the next segment, keep the same movie path and change the start. Use --cast with the movie's existing cast-lock JSON if available. With no registry the underlying Turbo workflow can build one. New runs use the normal Gemini API and local speech models. Output is isolated under KhmerDub_Output/TurboR2 in a folder keyed to the movie file. Run segments of the same movie sequentially.

## Automatic checks

- A recurring non-lead role can receive a new, unused voice when at least four cues and 80% of its lines support a conflict, with corroborating visual evidence. Reserved lead voices, manual confirmations and ambiguous overlap cases are protected. Verified replacements are saved by movie and character ID.
- For an individual line the pipeline can reassign a speaker from a matching nearby voice cluster and corroborating evidence. It also checks short continuous turns where the camera starts on a listener.
- Two identical short recognition sequences from one speaker, separated by a measured vocal pause, can be split into separate cues. Possible gaps without enough evidence go to r2_review.json. That list can contain recognition noise or neighboring words.
- A surviving strong acoustic conflict stops the new movie run before synthesis. Check the source and cast, then resolve the conflicting assignment before rerunning. The launcher also checks cue identity after translation, voice ownership, reference paths and the presence of generated audio. It does not replace listening review.
- The 25-minute R1 regression test uses r2_retest.py and film-specific pickup edits. The general launcher does not include these line numbers or dialogue changes. r2_verify.py checks timing, player switching and video decoding. test_turbo222_r2.py uses synthetic data. r2_integration.py exercises the stage hooks with the saved movie features and mocked upstream and downstream stages.

