# MRT3 Research Director

**Draft 1 · January 1, 2027 · Design for a future project**

Daniel supplies a research question, one or two provisioned Vast.ai nodes, SSH profiles, approved data locations, a baseline and a budget. He reviews one dry run. The system then trains, brings results back to the Mac, compares them in Practice Studio and chooses the next permitted experiment. Daniel returns to a short blind listening session, a cost report and a record of every result, including failures.

This draft grants no permissions, schedules no work and changes no Phase 5 gates. All commands, interfaces and file layouts described as proposed are design targets.

## 1. The first musical question

**Can a retrained model more often produce a 20–30 second phrase worth playing over from just a guide and prompt, while still responding when the guitarist joins?**

Use a fixed baseline and compare like for like. Before training, declare the prompts, guide beds, seeds, evaluation windows, guitar entry points, number of attempts, evaluation rules and listening budget. Measure three outcomes separately.

| Question | Evidence |
|---|---|
| Would Daniel keep this phrase? | Blind keep, skip, neither or unsure. Report distinct keepers per listening minute and attempts to first keeper, including sessions with none. |
| Does the band respond to playing? | From the same verified history, compare no guitar and two different recorded answers. Measure timing and harmony, then ask whether the musical answer changed usefully. |
| Can he return to it tomorrow? | Bookmark the phrase, try another branch, start fresh and replay the entire saved history. Compare all output codes and decoded PCM on the pinned system. Measure time to first audible output separately. |

Use the [Phase 5 evidence contracts](MRT3_EXPERIMENTATION_PREPLAN.md#evidence) and the phrase resurrection and Next Jam proposals in `practice-studio/docs/STUDIO_DRIVE_PLAN.md`. A technical change can earn a listen. Daniel decides whether it sounds better. Guide-only experiments and simulated guitar responses cannot establish live playability.

## 2. One approval for a bounded campaign

A **campaign** is a versioned plan with a finite set of permitted actions. The Mac compiles it into a resolved manifest, shows a dry run and records Daniel's approval of that manifest's digest. A restarted controller can read the approval. No chat history is required.

| Daniel provides once | What the dry run resolves |
|---|---|
| Goal, baseline and stopping rule | Exact base and adapter identities, baseline export, recipe IDs, allowed ranges, maximum rounds, acceptance criteria and tie policy |
| One or two machines already rented | SSH host aliases, instance IDs, pinned host identities, GPU and disk requirements, working directories, allowed hours and idle policy |
| Local or remote dataset locations | File manifest and hashes, permitted destinations, eligible recordings, QA decisions, track-level split, allowed transfers and estimated bytes |
| Resources and time | UTC deadline, aggregate GPU-hours, provider cost ceiling, storage and transfer allowance, local render count, retries, agent calls and token limits |
| Decision authority | Permitted follow-ups, reviewer requirements, notification destination if authorized, escalation conditions and end-of-run behavior |

**Illustrative offline rehearsal.** The names are placeholders. An unresolved reference blocks execution. This example exercises the scheduler with two simulated nodes and recorded decisions, without a network connection.

```yaml
campaign: director_rehearsal_01
mode: simulate
goal: compare_guide_only_keepers_and_guitar_response
baseline: fixture_baseline
data_manifest: fixture_split_v1
nodes: [fake_a, fake_b]
recipes: [control, variant]
allowed_followups: [repeat_on_second_seed, stop]
evaluation: matched_studio_fixture_v1
limits:
  rounds: 2
  simulated_training_jobs: 4
  concurrent_jobs_per_node: 1
  retries_per_job: 1
  elapsed_minutes: 15
  gpu_hours: 0
  provider_usd: 0
  new_mlx_renders: 0
  agent_calls: 0
```

For a real campaign, list the exact bounds for each variable. The dry run enumerates every initial arm, worst-case expansion including retries, matched controls, mandatory tests, transfers and costs. It identifies gates already supported by applicable evidence and any missing human judgments. Unknown cost, scope or permission must be resolved before the affected work starts.

**Advance automatically** through routine stages, approved retries and predeclared branches when evidence passes. Do not ask Daniel to relay a review or approve each increment. Queue independent work when one arm is blocked.

**Pause the affected work** for changed objectives, new data or destinations, broader privileges, budget increases, unresolved evidence, exhausted retries or required listening. An amendment gets a new digest, an explicit decision and a link to its predecessor. Existing project gates and platform approvals still apply. Never infer approval from elapsed time.

## 3. Where it runs

| Component | Responsibility |
|---|---|
| Mac controller in proposed `src/mrt3_goose/research/` | Own the queue, approvals, durable state, budgets and all side effects. A local service can restart it after login. |
| Remote worker on each approved node | Run a detached, identified training job with a deadline. Write heartbeats, metrics, completed checkpoints and a terminal receipt. Survive loss of the SSH connection. |
| Mac evaluation worker | Verify downloads, stage candidate exports separately from active models, drive the simulator over MCP, run local MLX evaluation and publish to the experiment catalog. Serialize heavy local jobs initially. |
| Director and reviewer | Read a compact evidence packet at decision points. Propose the next eligible action and independently challenge the evidence. Return structured decisions. |
| Independent spending monitor | Enforce preauthorized provider actions and deadlines even during Mac sleep, process failure or network isolation. Report any unresolved rental charges. |

Proposed tracked files live in `research/campaigns/<name>/` for the plan and YAML rules, `research/agents/` for role prompts and response schemas, and `src/mrt3_goose/research/` for the controller, workers and adapters. Runtime state lives under ignored `data/research/<campaign-id>/`. Keep SSH keys, API credentials and machine-specific secrets outside prompts, manifests and Git.

### How agents participate

A Python service can invoke a fresh director or reviewer on demand through [Codex noninteractive mode](https://learn.chatgpt.com/docs/non-interactive-mode) with a structured output schema. An implementer such as Neon can use a separate adapter if it supports unattended invocation. Verify access and error handling for each backend before enabling it. A campaign with a fixed decision table can run entirely without an agent.

Give each role the frozen objective, currently eligible actions, remaining budget, relevant evidence IDs and previous decisions. Require a response containing an action, approved recipe ID if applicable, evidence references, rationale, predicted cost and uncertainties. A replication request might look like this.

```json
{
  "action": "repeat_on_second_seed",
  "recipe_id": "variant",
  "evidence_ids": ["pair_001", "health_001"],
  "rationale": "The first paired result warrants the planned replication.",
  "predicted_new_jobs": 2,
  "uncertainties": ["one seed so far"]
}
```

The controller validates the response against current state and calculates costs itself. Agent text cannot become shell commands or grant new authority. Keep reviewer and implementer sessions separate. Bound delegation, repair attempts and total agent use across every role. An unavailable agent leaves a durable decision request. For the first deployment, freeze code during campaigns. Later, allow isolated repairs with independent review and tests. Changes affecting the experiment require a new version and revalidation.

**Waiting costs zero model calls.** A timer or worker event wakes the controller. It checks progress, free disk, heartbeat age, remaining time and billing. No model reads routine logs or answers periodic “still running?” questions. Record agent calls, tokens where available, GPU usage, storage and transfer separately.

### A two-node example

Daniel approves a control and one variant with a conditional second seed. The controller starts one job on each node. Node B finishes first. The Mac verifies its adapter, saves its evaluation results when the required gates allow, and applies B's idle policy. No agent needs to watch the training log. When A finishes, the controller assembles the matched comparison. The reviewer checks both attempts. If the signal merits replication, the controller schedules the second paired seed within the original allowance. Otherwise it closes the branch and prepares the listening queue.

## 4. From training to a listening queue

1. **Preflight.** Pin both repositories, dirty source digests, dependencies, base checkpoint, export signature and dataset split. Verify paths, free space, compatible GPUs, simulator isolation, agent access and spending controls. Resolve the exact assets before transfer. A dry run has no billable side effects.
2. **Prepare inputs.** Prefer verified existing shards. If authorized, copy only allowlisted recordings to a specified node, then demix, run QA, apply recorded approvals and tokenize. Hold ambiguous QA cases for a decision. Exclude sealed material and keep private DI recordings on the Mac. Use the [cloud prep scripts](scripts/cloud/) behind explicit manifests.
3. **Qualify training.** Apply [repository verification gates 1–3](AGENTS.md#6-mandatory-verification-gates). Check local audio invariants, real checkpoint parity, then the single-track sanity test before multi-show training. Reuse a prior qualification only for its documented scope. A required listening decision can be completed before the unattended portion.
4. **Dispatch.** Reserve budget and record a unique attempt before launching. Give each node one independent job at a time. With two nodes, run matched arms in parallel. With one, run the same arms serially. Keep output paths separate and record hardware differences. Use [the training CLI](src/mrt3_goose/cli/train.py) with a frozen configuration.
5. **Collect.** Fetch completed, step-specific adapters, metrics and manifests into a temporary local directory. Verify expected identity, sizes and hashes before publishing. A partial transfer resumes independently of training. Begin local evaluation while another independent job runs.
6. **Evaluate on the Mac.** Honor Gate 4, including held-out and dry guitar evaluation before merge and MLX export. When a listening judgment is required, present one batch and pause candidate promotion until it is complete. Then use [the export CLI](src/mrt3_goose/cli/export.py) with a unique candidate ID and isolated output location. Leave the active rig untouched.
7. **Test through Studio.** Connect to a dedicated simulated Studio Drive MCP instance with devices disarmed. Use a registered scenario and the verified fixture. Save Model Send captures, control schedules and cleanup evidence. Confirm routing and recovery. Pass verified input to the local MLX runner. The Studio bridge supplies conditioning audio, and the runner evaluates the candidate model. Record the two stages separately. A preapproved CLI fallback must pass the same parity test and be labeled.
8. **Compare and decide.** Catalog every trial, including nulls, failures, cache hits and incomplete attempts. Use the frozen scorer, matched controls and a blind, loudness-matched player. The director may stop, repeat, select another approved arm or ask for review. A reviewer checks lineage and gate evidence before expansion. No automatic promotion to a live preset.

### Recovery depends on which files were saved

The existing [Vast transfer script](scripts/cloud/vast_sync.sh) provides useful SSH and rsync operations. Its normal pull explicitly excludes optimizer state. Its push uses an exclusion list. Add a campaign-specific file allowlist and separate the two transfer purposes.

- **Evaluate locally.** Fetch the numbered LoRA adapter, configuration, base digest, training step, metrics and manifest.
- **Continue training.** Retain a consistent snapshot of the matching adapter, `train_state.json`, `opt_state_latest.npz`, configuration, random state and exact shard order. Publish a completion marker only after the checkpoint set is stable. Verify compatibility against [the training loop](src/mrt3_goose/train/loop.py). A weight-only restart is a new branch and requires an allowed recipe.

Do not destroy the sole copy of a required checkpoint. When recovery on another node is part of the plan, verify a full copy at an approved independent location before relinquishing the original.

## 5. Surviving interruptions and enforcing limits

Use a local transactional job store with an append-only event history. Retain the approved plan, reservations, worker receipts, agent decisions and artifact manifests. Link each local evaluation to its Phase 5 study, trial and attempt IDs. The [experiment catalog](src/mrt3_goose/experiments/catalog.py) remains the index for musical evidence.

Each job has a stable ID derived from its approved inputs. Every dispatch, including a retry, has a separate attempt ID. A worker receiving the same dispatch twice returns its existing status. Only one controller can claim the same job. A software restart reloads the queue and reconciles it against worker receipts before deciding what to start.

| Event | Required behavior |
|---|---|
| Mac sleeps or SSH drops | Remote jobs continue to their authorized cutoff. On reconnection, query the same job ID. An unknown result stays unresolved. Never blindly launch a replacement. |
| Worker stalls or runs out of memory | Bound retries. Resume a verified checkpoint if permitted. A batch-size or learning-rate change requires a separately approved arm. |
| Agent exits or produces invalid output | Save the failed decision, retry within the agent allowance or pause that branch. Unrelated scripted work can continue. |
| Transfer fails or a file differs | Quarantine the incomplete copy. Retry transfer only. Preserve the source. |
| Cost telemetry fails or the deadline approaches | Stop admitting jobs, preserve progress and apply the approved idle policy. Escalate unresolved billing exposure. |
| Pause, cancel or restart | Pause stops new launches. Cancel also signals owned jobs to checkpoint and exit. Report confirmed worker and rental states separately. Resume only after reconciliation. |

**Budget rule.** Before starting work, reserve its worst-case incremental cost in a transaction shared by both nodes. Count running and idle rental time, storage, transfer, agent limits and a shutdown margin. Charge attempts before dispatch, including failed calls. Reconcile actual usage afterward. Never reset counters on retry or process restart. A verified cache hit consumes no new render slot. A missing digest, changed runtime state or damaged output invalidates reuse.

Daniel provisions the nodes. The default authority covers job control over SSH. Renting, extending, stopping or destroying a provider instance each requires an explicit policy. [Vast documents that stopped instances still incur storage charges](https://docs.vast.ai/guides/instances/pricing). Exiting the training process alone does not end the rental. Before a paid unattended run, demonstrate a cutoff independent of the Mac, or classify the campaign as supervised. Report any storage or billing that remains active.

## 6. How the next experiment is chosen

A fixed decision table handles obvious cases. An agent is useful when multiple approved follow-ups remain plausible.

| Evidence at a decision point | Next action |
|---|---|
| Invalid lineage, leakage, clipping or broken controls | Quarantine and diagnose. Do not count it as a musical loss. |
| One promising matched comparison | Use the reserved replication on a different seed or guide. Keep the reference fixed. |
| Better validation loss and worse guitar response | Report the trade-off. Try an approved alternative only if the plan allows it. |
| No credible gain after the planned repetitions | Stop that branch and release unused reservations. |
| Viable finalists | Freeze the shortlist before opening the designated confirmation set. Return a blind queue. |

Keep exploration and confirmation separate by recording group. Never feed a sealed result back into adaptive selection in the same campaign. Phase 5's sealed C1 remains excluded. Log which decisions were automatic, which an agent proposed, and which required Daniel. Never claim a keeper rate without human ratings.

### What Daniel gets back

- A one-page report with the question, completed and failed jobs, matched results, remaining uncertainties, spend by category and current state of every node.
- A short local blind audition with the baseline, candidates, hidden repeats and an option to keep neither. Store impressions before revealing identities.
- A replay record for each keeper, with original audio, exact phrase boundaries, model and input references, controls, seed and history from reset.
- A ranked list of next questions with cost estimates and a clear description of anything that requires a new decision.

## 7. Delivery sequence and acceptance

| Slice | Demonstration before expanding |
|---|---|
| A · Local rehearsal | Simulate two workers, one failure and a controller restart. Run a six-hour simulated wait with zero agent calls. Reject duplicate dispatch, an unapproved action and any attempt over budget. Produce a report without network, GPU or MLX use. |
| B · Local evidence | Compare two existing approved checkpoints or archived outputs through the Phase 5 evaluation path. Verify the agreed MCP scenario against CLI, reject stale evidence, rebuild the index and reproduce a bookmarked take. |
| C · One provisioned node | Dry-run the exact transfer list and cost bound. With separate authorization, complete one bounded job, disconnect and reconnect, recover the checkpoint, verify local evaluation and confirm the rental policy executed. |
| D · Two nodes | Demonstrate concurrent reservations, serial Mac evaluation, an interrupted transfer and safe recovery when one node disappears. A shared one-job budget admits only one worker. |
| E · Delegated decisions | Run the director and reviewer against recorded evidence first. Prove invalid actions fail closed, a reviewer can stop expansion and an in-scope replication proceeds without a human handoff. |

**First implementation ticket.** Build the local simulator, a small campaign validator and a status report. Proposed operator commands are `plan`, `start`, `status`, `pause`, `resume`, `cancel` and `report` under `mrt3-research`. Start with a fake clock, fake nodes and fixture evidence. Defer live credentials, paid jobs and model changes until the recovery and budget tests pass.
