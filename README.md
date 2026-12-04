# lora-lab

A local lab for evaluating LoRAs with ComfyUI: it renders a balanced grid,
scores each image on separate axes, and ranks candidates with confidence
intervals instead of a single hand-assigned average.

lora-lab is built for **person LoRAs**: subject fidelity is measured on faces
(YuNet + ArcFace), and the defect catalogue checks faces, hands and anatomy.
Object, product or style LoRAs are not supported.

> **Status:** rendering, persistence, the scoring core (subject calibration,
> attribute adherence, VLM defect judge, health metrics), judge calibration
> against a human gold set, blind A/B acceptance and paired run comparison are
> implemented and tested.

## Why

Averaging a handful of 1–5 ratings mostly measures which cells happened to be
rendered how often. Two seeds of the same LoRA can differ by a full point, and
one scenario can be systematically harder than another. lora-lab instead:

- **balanced grid** — every combination of LoRA, epoch, strength, scenario and
  seed, with the *same* seeds across all LoRAs
- **idempotency** — every job has a hash over all render-relevant parameters; an
  interrupted run resumes where it stopped. The saved ComfyUI prompt ID is
  reused if the server still knows it. Stop removes only lora-lab's queued
  prompt; a prompt already executing may finish safely in ComfyUI
- **separate measurements** — the report shows face fidelity, prompt adherence
  and image quality alongside the combined score. Defects, stability and
  robustness are reported separately, not averaged into that score
- **confidence** — ranking uses a lower confidence bound, not a mean

## Quick start

```bash
git clone <repo> lora-lab && cd lora-lab
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"

# the committed config is an example; put your real one in config/local/
mkdir -p config/local
cp config/subjects.yaml config/scenarios.yaml config/grid.yaml config/local/
$EDITOR config/local/*.yaml

.venv/bin/lora-lab doctor          # bindings, grid, ComfyUI
.venv/bin/lora-lab plan            # job count + time estimate
.venv/bin/lora-lab generate --limit 8
.venv/bin/lora-lab serve --host 0.0.0.0 --port 8099
```

`doctor` works without a running ComfyUI: widget mapping falls back to a
built-in table for the MOSS nodes.

## Web UI

Most of the setup no longer needs a terminal. Open `http://<host>:8199/`:

| Page | What it does |
|---|---|
| **Übersicht** | suggested next step and recent renders |
| **Einrichtung** | edit scenarios and subjects, manage reference images, and configure test combinations |
| **LoRAs** | scan `models/loras`, pick candidates, assign them to a subject, set epochs |
| **Rendern & bewerten** | smoke-test, continue or queue a render plan, score completed jobs and watch live progress |
| **Auswertung** | image comparison, ranking, scenario matrix, strength/epoch curves, paired A-vs-B comparison |
| **Prüfwerkzeuge** | Gold-Set for manual labels, Blind-A/B for anonymous voting, and a link to Fizgig (`FIZGIG_URL`, default `http://localhost`) |

Use **Smoke-Test** for one comparable render per candidate, or **Grid starten**
to render the current grid. To render the remaining cells of an existing run,
select its saved plan and use **Grid fortsetzen**. The buttons preview the
number of new images (assuming one image per remaining job). Under **Bilder bewerten**,
**Fehlende Scores berechnen** fills missing, incomplete or outdated scores
without replacing matching scores. **Alle neu bewerten** also recalculates
existing scores. Both actions are available per run and across all runs. Only
completed jobs with saved images are scored; nothing is rendered again.
The Run page shows how many images have complete VLM checks. The web Report
keeps the image comparison and individual scores visible immediately, but only
ranks a comparison group when all its images have complete, usable prompt and
defect checks and the prompt scores are comparable.

Choose candidates on **LoRAs** and scenarios under **Einrichtung → Testkombinationen einstellen**. On
**Rendern & bewerten**, use **Name des Laufs** to name the current plan before rendering or
queueing it, without changing the grid settings. **Renderplan zur Warteschlange
hinzufügen** queues the full render plan, whether it's the
current grid or a saved render plan.
Changes to the selection do not affect entries already queued. **Nach dem
Rendern scoren** fills missing scores for that run before the next one starts.
After rendering and any automatic scoring attempt, the completed item disappears
from the queue. Scoring errors (including an unavailable VLM) are shown under
**Bilder bewerten** and don't stop the queue. Use **Fehlende Scores berechnen**
on that run to retry missing scores without rendering again. Render errors
still stop the queue and leave the failed item visible.
The queue is stored in SQLite. After a pause, error, or app restart, use
**Warteschlange starten / fortsetzen**. Completed renders and existing scores
are reused. Removing an unfinished entry leaves its results intact.

Reference images are uploaded in the browser into a folder per subject; the
built-in folder browser picks existing dataset folders instead. Existing
config files can still be edited by hand — the UI writes the same
`config/local/*.yaml`.

## Configuration

| File | Contents |
|---|---|
| `config/project.yaml` | ComfyUI URL, data directory, optional local output mount |
| `config/subjects.yaml` | trigger word, reference and training folders |
| `config/scenarios.yaml` | prompts + binary attributes (the contract with the judge) |
| `config/grid.yaml` | LoRAs, epochs, strengths, seeds, node bindings, render profiles |

Files in `config/local/` override the committed examples, so a clone runs out of
the box and a real installation keeps its own prompts out of git.

### Bindings

`grid.yaml` addresses workflow nodes by id. For the bundled MOSS workflow:

```yaml
bindings:
  lora_node: 11      # the LoRA under test
  positive: {id: 4, input: text}
  negative: {id: 5, input: text}
  seed:     {id: 7, input: seed}
  save:     {id: 9, input: filename_prefix}
  size_node: 6
  drop_nodes: [12, 13]   # note + prompt-list helper
```

The runner sets node modes from the binding rather than from node titles, and
records the resulting prompt. New runs freeze the resolved grid, scenarios,
subjects and API workflow in SQLite. An unchanged grid resumes its existing
run; changed inputs get a separate run. An explicit `--run-name` cannot be
reused with different inputs. The manifest references external model files;
it does not archive checkpoints or datasets. A genuine bypass (`mode = 4`) is resolved by
reconnecting the model chain, which also gives a real `base_only` baseline.

### Render profiles

`fast` is the everyday path (8 steps, CFG 1, distilled speed LoRA). `reference`
is the quality reference (30 steps, CFG 4, `res_multistep`, no distilled LoRA).
A ranking measured only on the fast path can be distorted by the distillation,
so the top candidates are re-checked on the reference profile.

## Commands

```
lora-lab doctor                 validate config, workflow bindings, ComfyUI
lora-lab plan                   expand the grid, estimate duration
lora-lab generate [--limit N]   render (idempotent, resumable)
lora-lab status                 progress from SQLite
lora-lab score [--identity]     run scorers over stored images
lora-lab score --vlm-url URL --vlm-model NAME
                                attribute verdicts from a local VLM
lora-lab report [--json]        rank LoRAs from stored scores
lora-lab compare A B [--run-a R --run-b R]
                                paired difference of two operating points
lora-lab calibrate              judge agreement (Cohen's kappa) with the gold set
lora-lab check-refs             verify references are held out from training
                                (exact hashes + face near-duplicates)
lora-lab discover               scan /datasets and /models/loras, print config
lora-lab import-fizgig /fizgig  list training runs and their settings
lora-lab audit PATH             dataset audit (resolutions, captions, duplicates)
lora-lab import-fizgig FILE     training parameters from a .safetensors header
lora-lab serve                  web dashboard
```

## Scoring

Each image is scored on the following axes:

| Axis | Source | Missing data |
|---|---|---|
| `identity` | ArcFace (ONNX) similarity to the subject's reference centroid, calibrated to P(same subject) | `None` when no face/reference, never 0 |
| `critical` | face count from YuNet: more than one face is a critical defect | `None` if detection failed |
| `adherence` | weighted share of satisfied attributes from the scenario checklist | `None` when nothing could be judged |
| `defects` | VLM yes/no per catalogue defect, severity-weighted index; critical keys fail the image, severity ≥ 2 blocks a pass. `clothing_ignored`, `expression_mismatch` and `background_leak` are judged against the scenario prompt, which goes into the request | `None` when nothing could be judged |
| `quality` | model-free health (resolution × sharpness); an aesthetic scorer can replace it | `None` if unreadable |

Identity runs entirely on ONNX: YuNet for face detection, ArcFace
(`w600k_r50`) for the embedding, both baked into the image. No InsightFace
build, no GPU needed. The calibration is fitted on genuine and impostor pairs
from your own reference sets, so a raw cosine of 0.45 means the same thing in
every run. Attribute
verdicts come from a local VLM over an OpenAI-compatible endpoint (vLLM,
llama.cpp, Ollama, LM Studio) or from a JSON file (`--verdicts`) for offline or
human review rounds. Refusals and malformed answers are counted per run, not
raised. Incomplete judge answers can be retried with “only missing scores.”
Scores record the judge and checklist, or the effective reference embeddings
and face models, as applicable. Reports use the latest score and its own
metadata. Legacy results remain readable but their provenance is marked as
unknown. A model replaced in place behind the same VLM name cannot be detected.

### Reading the ranking

Compare settings within the same subject, render profile and condition. By
default, each image's combined score weights face fidelity at 45%, prompt
adherence at 35% and image quality at 20%. Only axes measured comparably
across the group count. For example, if face fidelity is unavailable for one
scored image, the whole group uses prompt and quality in a 35:20 ratio;
the missing face score is not a zero.

**Gesamt** is the mean combined score for a setting, with each scenario
counting equally. **Rank** is determined by the lower bound of the 95% bootstrap
interval (LCB): higher is better, with the mean breaking ties. The interval is estimated by
resampling scenarios and then seeds within them. A setting can therefore rank
first without the highest mean; the bound is not a minimum for future images.

### Trusting the judge

The VLM is checked against your own labels (**Gold-Set** page). Agreement is
Cohen's kappa per judge (attributes, defects). From 30 labelled answers on:
kappa ≥ 0.6 is trusted, 0.4–0.6 shows a warning, below 0.4 the axis is
dropped from the ranking. The adherence judge and the defect judge each send
one request per image.

### Acceptance and comparing training runs

**Blind-A/B** shows two images of the same subject, profile, condition, scenario
and seed, without labels. It takes up to six finalists per ranking group. Votes
are fitted with Bradley-Terry (ties count half) and a bootstrap interval.

`compare` subtracts B from A over shared scenario/seed cells in the same
subject, profile and condition, using only the axes measured on both sides of
each cell. Copy the full operating point from the report; a short selector
such as `lora@ep20@s1` still works when it is unambiguous.

## Trainer metadata

Fizgig (like kohya) stores training parameters in the safetensors JSON header as
`ss_*` keys. `import-fizgig` reads them without torch:

```bash
lora-lab import-fizgig /path/lora-000066.safetensors --json
```

Rank, LR, optimizer, epochs, trigger, bucket info and `lownoise_pct` can be
imported instead of typed in by hand.

## Unraid / Docker

```bash
cd docker
docker compose up -d          # pulls ghcr.io/lum1nat0r/lora-lab:latest
```

The image is built by `.github/workflows/docker.yml` on every push to `main`.
An empty `config` mount is seeded from the examples baked into the image, so a
fresh deployment starts without copying files first.

The host port is set with `LORA_LAB_PORT` (default 8199); the container always
listens on 8099. `COMFYUI_URL` points at the existing ComfyUI container.
`FIZGIG_URL` is the address of the nav link to Fizgig; the browser opens it, so
use an address your machine can reach. When its output folder
is mounted (`COMFY_OUTPUT_DIR`), images are read from disk instead of over HTTP.
The mount contract and the container paths for subjects, references and
datasets are in [docs/PATHS.md](docs/PATHS.md).

## Architecture

```
config/                    experiment plan (YAML); local/ is uncommitted
workflows/                 ComfyUI exports (UI and API format)
src/lora_lab/
  config.py                pydantic models + loader
  comfy/workflow.py        UI -> API, bindings, bypass, hashing
  comfy/client.py          /prompt, /history, /view, /free
  grid.py                  job expansion
  runner.py                rendering, resume, persistence
  db.py                    SQLite (runs, jobs, images, scores)
  audit.py                 dataset audit
  importers/fizgig.py      safetensors metadata
  web/                     FastAPI dashboard
```

## Roadmap

Done: judge calibration against a gold set, VLM defect judge, prompt-aware
defects, blind A/B with Bradley-Terry, paired comparison of operating points
across runs.

Training stays in Fizgig; lora-lab only links to it.

## License

MIT
