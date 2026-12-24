# Desktop window performance, November 16, 2026

This pass was made on a branch, beside the trunk's own ([performance](performance.md)), and merged on December 24. Of the changes below the
trunk has all but the first: it reads only the blocks that a day's looks and dwells name, so a day's text no longer fills the cache, and an
append is not parsed as a prefix. The numbers were not measured again after the merge. `eval/benchmark_capture_index.py` and
`eval/benchmark_graph_draw.mjs` are in the history at `c7ac624`.

The reported slow search, graph interaction and note opening were investigated on the Windows
workstation with its current vault: 23 indexed days, about 33,500 units, 1,740 notes and 53.5 MiB
of current-day capture. Initial live HTTP observations included 0.8–1.2 s graph loads and
1.1–1.6 s searches when capture required reindexing, versus about 8 ms for a search scoped to a
finished day. These observations are not controlled latency distributions. A subsequent warm
sample on the same original installed app was much faster: graph 18 ms, note refresh/read 37 ms,
and search 14 ms medians. Capture activity and background work materially change the result.

A cProfile trace attributed most slow-search time to source refresh/indexing, including block-log
parsing, cache-size accounting and database writes. It also showed a retry when another index
writer committed. Profiled times include instrumentation overhead and concurrent live work;
the controlled comparisons below use isolated workloads instead.

## Changes

- Block-text projections reuse complete append-only JSONL prefixes. Only new bytes are parsed.
  New projections copy the prior text maps, so readers keep independent snapshots. The 32 MiB
  cache remains bounded, with conservative per-entry accounting. Replacements, same-size edits,
  truncation, compaction, older requested prefixes and incomplete UTF-8 tails retain cold-read
  correctness. An in-place rewrite that also grows the same inode remains outside the append-only
  protocol, as recorded in [search](search.md).
- Search freshness still checks new capture. When all derived units, graph entries and vector
  coverage are unchanged, a bounded, generation-bound fingerprint lets `ensure` advance the
  source stamp without deleting/reinserting the day's rows. Explicit `update` still rebuilds.
  New evidence, changed metadata, new embeddings and another writer invalidate this shortcut.
- The note graph synchronizes the notes folder and generates missing daily notes. Reading an
  existing graph no longer reindexes today's capture. Existing daily notes still refresh when
  opened, and capture continues its normal note-writing work.
- A recorded note can refresh and return through `/note?path=…&date=…`. The note panel no longer
  fetches an unused full day view first. Mismatched day/note identities fail explicitly, and
  superseded note reads are aborted.
- The note panel reuses its rendered Markdown subtree until the note, links, highlight or open
  handler changes. Its parent now passes a stable open handler. Typing no longer rebuilds a
  large open note on every key.
- Graph animation scheduling stops while the document is hidden, resumes pending work when
  visible, and removes its visibility subscription and deferred callbacks on disposal.

## Controlled comparisons

Windows 11 build 26200, AMD Ryzen 7 9800X3D, Python 3.11.9, Node 24.11.1 and headless Chromium
156. Browser workloads use 1600×1000 at scale 1. They are development-build measurements,
not native WebView2 frame-rate guarantees. Capture uses one warmup and five timed samples;
browser workloads use five warmups and 31 samples. See the reports for source hashes, raw
samples, exact boundaries and environment details.

| Named workload | Before median | After median | Output check |
| --- | ---: | ---: | --- |
| Synthetic capture search after position-only appends | 145.4 ms | 62.4 ms | Evidence and complete indexed-unit hashes identical |
| Synthetic capture cold index | 348.2 ms | 359.5 ms | Complete indexed-unit hash identical |
| Parent typing with a 532,666-byte, 1,800-row note, React update | 36.6 ms | 0.3 ms | Rendered note DOM hash identical |
| Same typing operation, Playwright plus two animation frames | 65.5 ms | 32.3 ms | Same DOM check |
| 1,800-node graph, ordinary selection redraw | 0.5 ms | 0.6 ms | Canvas pixel hash identical |
| Same graph, broad search redraw | 1.5 ms | 1.5 ms | Canvas pixel hash identical |

The graph redraw did not improve; the larger win is removing unrelated note rendering and source
refresh from interactions. The cold index did not improve either. Its traced peak increased from
24.4 MB to 28.4 MB; this is a traced allocation measurement, not RSS. The additional fingerprint
and projection accounting trade some cold work for cheaper repeated refreshes. Cache accounting
and admission remain bounded; no universal memory or latency claim follows from these results.

Reports: [capture before](../eval/results/window-capture-before-2026-11-16.json),
[capture after](../eval/results/window-capture-after-2026-11-16.json),
[note before](../eval/results/window-note-before-2026-11-16.json),
[note after](../eval/results/window-note-after-2026-11-16.json),
[graph before](../eval/results/window-graph-before-2026-11-16.json),
[graph after](../eval/results/window-graph-after-2026-11-16.json).

```powershell
uv run python eval/benchmark_capture_index.py --repeats 5 --output test-results/window-capture-current.json --compare eval/results/window-capture-before-2026-11-16.json
node eval/benchmark_note_render.mjs --output test-results/window-note-current.json --compare eval/results/window-note-before-2026-11-16.json
node eval/benchmark_graph_draw.mjs --nodes 1800 --repeats 31 --output test-results/window-graph-current.json --compare eval/results/window-graph-before-2026-11-16.json
uv run python eval/profile_desktop_api.py --note-refresh --output test-results/window-desktop-current.json
```

The last command reads the running local vault and stores counts, timings and response hashes,
not note bodies. Its live outputs and timings can change as capture continues. It measures HTTP,
not native window startup, model loading or painting.

## Validation and remaining scope

Focused capture/index/notes tests: 77 passed. Viewer unit checks: 12 passed. Browser checks:
eight passed, including graph hiding/resuming, note navigation, highlighting, Markdown safety,
and live search. Production build, type checking, lint, contract generation checks, shared
contracts and transport tests passed. The full Python run had 476 passed, 13 skipped and the
same eight previously reproduced failures in review fixtures and Windows early-epoch input tests.

Native cold-start latency, first mounting of very large notes, long-session RSS and representative
GPU frame pacing remain to be measured. Meaning-search coverage is unchanged; these changes do
not fill the vault's existing unembedded units. The installed viewer contains additional Training
features absent from this checkout; its deployment must preserve those assets and API routes
instead of replacing the full packaged application with this checkout's build.
