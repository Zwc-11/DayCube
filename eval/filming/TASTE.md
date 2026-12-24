# When would the same camera choice be wrong?

TakeOne research note, 12 December 2026. DAYCUBE base `afb3d9d`. Local pilot only.

An editor may want to celebrate a winner or to stay with the person who lost. A camera crew
needs to keep the right reaction available before it happens. The eventual objective is to
predict which alternative a particular filmmaker would select, given their direction and what
the audience has already seen. We tested one prerequisite and built a separate way to collect
the human judgments the larger question needs.

## What ran

1. **Shot context.** Using the labels from [Argaw et al., AVE, ECCV 2022](https://github.com/dawitmureja/AVE),
   pair two six-shot histories in one scene whose most recent shot has identical scale,
   composition type, angle and movement. There are two possible assignments of the next
   two camera descriptions. Recover the one in the released edit. No video, dialogue, titles,
   scene IDs, candidate timing, emotion or personal judgments are model inputs.
2. **Editorial intent.** Independently audit whether different editorial goals produce opposing
   selections from the same raw material in [MEDit-Bench](https://ogatakatsuya.github.io/medit-bench/index.html).
   No MEDit decisions were used in training or model selection.
3. **Preference collection.** The local study in `exports/directing-lab/index.html` shows two
   versions made from the same three synthetic stills, with two director briefs. It measures
   a different task from the AVE model. It has no model predictions or invented human votes.

The experiment uses a matched comparison and a standard logistic loss. The proposed contribution
is the selection of difficult alternatives together with an intervention on the directing brief.
The evidence below only supports a claim about recovering edit structure.

## A paired training example

Let h and k be non-overlapping shot histories from one scene. The recorded next formats are
A and B respectively. Score the four possible combinations with the same network s.

```text
u = s(h, A) - s(h, B)
v = s(k, B) - s(k, A)

ordinary loss = (softplus(-u) + softplus(-v)) / 2
crossed loss  = softplus(-(u + v))
```

Any constant bias for A or B cancels from the second objective. The histories do not see each
other. Matching the last shot makes any last-shot-only rule tie. An assignment can be correct
when one individual choice is wrong. The full assignment is the unit scored here. The swapped
version is an experimental alternative, with no evidence a filmmaker actually rejected it.

Use one shared 29,024-parameter MLP. The 21 binary indicators for each shot preserve multi-label
sets, with 30 additional indicators of format or attribute equality at each lag. The lag-only
control learns 30 weights on those indicators. The simple repeat baseline counts exact
reappearances. The model receives no text from an LLM. These are structured labels for
cinematography, so the results say nothing about extracting them from pixels.

Of 196,176 source shots in 5,591 scene IDs, 3,811 were unusable, including 289 zero-length
intervals. Unknown, missing and 'other' categories break windows. Group and group-shot share an
indicator. Annotation order inside a multi-label field is ignored. We preserve source timestamps
in seconds and both window identities locally through `Split.proof(index)`.

Assign whole scene IDs by the first eight hex digits of SHA-256 modulo ten. Buckets 0–6 train,
7 selects the checkpoint, and 8–9 test. The two target positions must be at least seven shots
apart with different next formats. This gives two separate seven-shot windows within each pair.
Different pairs can overlap. Scenes with no eligible pairs do not enter the evaluation.

| Split | Scenes | Pairs |
| --- | ---: | ---: |
| Train | 2,905 | 138,589 |
| Development | 394 | 19,466 |
| Test | 860 | 43,877 |

This split holds out scenes. Different scenes from the same movie or director may occur across
splits. The comparison uses a selected subset of movie cuts, including dialogue patterns that
often repeat. It is neither a film-level split nor an official AVE benchmark score.

## Results on the local RTX 5070

Each scene receives equal weight, ties get half credit, and the table averages three training
seeds. The narrower slice requires that neither candidate's exact four-field format has
appeared anywhere in either history. It contains 6,861 pairs in 625 scenes.

| Scorer | All pairs | Neither seen | First five shuffled |
| --- | ---: | ---: | ---: |
| Last shot alone, exact tie | 50.00% | 50.00% | 50.00% |
| Repeat count | 57.59% | 50.00% | 57.59% |
| Learned lag weights | 63.61% | 57.70% | 55.81% |
| MLP trained independently | 63.80% | 58.22% | 55.59% |
| MLP with crossed loss | 64.21% | 57.78% | 56.53% |

The difference between MLPs was +0.41 percentage points. Its paired 95% bootstrap interval
was −0.15 to +0.94 points over test scenes, using 4,000 draws after averaging the three seeds.
There is no clear win over the independent MLP. The narrower slice slightly favors independent
training. The post-hoc shuffle keeps the final shot and both choices fixed and uses permutation
seed 829. The drop shows order sensitivity. It does not establish understanding of the plot.

Training used PyTorch 2.9.1+cu128 on Python 3.11.9, CUDA 12.8, one RTX 5070, driver 610.88,
FP32, batch 2,048, 12 epochs and seeds 17, 41, 73. AdamW used weight decay 0.01 with learning
rates 0.002 for MLPs and 0.025 for the lag control. Each scene carried equal total training
weight. Select by development scene accuracy, keeping the earliest maximum. All six MLPs
selected epoch one. Inspect early overfitting before increasing capacity.

Two separate invocations produced identical per-pair score arrays for all nine fits and the
repeat heuristic. Each peaked at 110.8 MiB allocated and 128 MiB reserved by PyTorch. This
excludes the CUDA context, other programs and any vision backbone. The timed regions took
15.38 s and 10.02 s respectively, with no separate warm-up. They include input transfer, nine
fits, validation, checkpoint writing and scoring, and exclude parsing, bootstrap and reporting.
These measurements do not forecast pixel-based training cost.

## Independent check of the motivation

The [published MEDit-Bench annotations](https://huggingface.co/datasets/kattyan/MEDit-Bench/blob/main/README.md)
contain 540 cut lists, three editorial messages per source and three annotations per message
for 60 videos. For two messages on the same video, look for one region selected by all three
editors of the first brief and none of the second, plus another region with the opposite pattern.
Require two consecutive whole-second ticks in each region. This yielded 107 of 180 message pairs,
covering 53 sources. Requiring five ticks yielded 100 pairs. These are counts of existence,
not the probability a given person will reverse a choice. Units within each source are dependent.
Annotator indices are local. Do not infer a persistent editor identity.

Timecodes remain HH:MM:SS:FF. For half-open source intervals the first included whole-second tick
is the start rounded up if FF is positive. The end uses the same rule and is excluded. This
does not assume 24 or 30 fps. Two empty intervals contributed no votes. Duplicate intervals
within one annotation never count twice. The labels carry the dataset's CC BY-NC-SA 4.0 terms.
Keep both datasets, per-example scores and research weights local. Use original cleared
performances for a product trial.

## Reproduction

Run from the DAYCUBE checkout in PowerShell. Download only the AVE annotation JSON linked by
the authors and save it as `exports/directing-lab/ave-source`. The required SHA-256 is
`f284c34324be441a3412bab3ce008865b94ad6a0412ccb524dff18660011d739`.
The training command expects a fresh output directory. The small unit tests need no GPU.

```powershell
$py = 'services/recon/.venv/Scripts/python.exe'
$lab = 'exports/directing-lab'
uv run --no-sync ruff check eval/filming
uv run --no-sync ruff format --check eval/filming
& $py -B -m pytest -q eval/filming -o addopts=""
& $py -B eval/filming/train_cuts.py "$lab/ave-source" "$lab/reproduction"
& $py -B eval/filming/check_cuts.py "$lab/ave-source" "$lab/reproduction"
```

The last step checks the code and checkpoint digests, reloads all nine checkpoints, verifies
that the entire test prediction arrays match and runs the shuffle control on CUDA. To rerun
the independent annotation audit, use the following public data pages. The audit checks
completeness and a pinned hash of the ordered annotations.

```powershell
foreach ($i in 0,100,200,300,400,500) {
    $url = "https://datasets-server.huggingface.co/rows?dataset=kattyan%2FMEDit-Bench&config=default&split=train&offset=$i&length=100"
    $dst = "$lab/medit-$i.json"
    if (-not (Test-Path -LiteralPath $dst)) {
        curl.exe -fsSL $url -o $dst
        if ($LASTEXITCODE -ne 0) { throw "Download failed for page $i" }
    }
}
& $py -B eval/filming/intent_audit.py $lab
```
