# Reviewed previews on develop

Run the standard V22004 preview first. Keep review files in the ignored scratch directory. They contain private dialogue. Use the same input path and interval when running the edit.

```powershell
.\.venv\Scripts\python.exe -B main.py --pipeline v22.4 --movie $movie --duration 300 --review scratch/review.json
```

The local JSON document contains a source field equal to the movie directory identifier and a signature computed by src.khmerdub.corrections.signature on pre_review04.json. An optional roles array adds named cast entries with cid, canonical_name, gender, rank and age_tier. Each entry in edits lists ids in source order, evidence describing the observation, and a speaker (cast identifier) or corrected text. Use multiple consecutive IDs only for fragments of one observed utterance. Provide both speaker and text in that case. An optional end extends a single corrected line within the gap before the next cue. Preserve confirmed decisions and leave multiple speakers for separate review.

An optional script array gives the final grouped source_ids, chinese, speaker and spoken Khmer for every turn. This mode needs the original glossary. The pipeline verifies alignment before using the script and repeats the protected name and meaning checks. Review scripts are drafts. Inspect the actual mix before release.

Reviewed runs have separate output directories. The synthesizer can copy matching takes from completed batches in the original preview. It reanalyzes them with the current timings and records the number generated in generation_metrics.json. A shorter reviewed run is not a cold benchmark.

When timing fails, the retry planner can extend its diagnostic window to identify crowded runs. Final placement still uses the requested duration, rate bounds and cutoff checks. Possible dialogue gaps continue to block approval even after a text edit.
