# GitHub Actions workflows

This guide covers the workflows in [`.github/workflows`](../.github/workflows).
It explains what starts each workflow, what it changes, and how contributors
and maintainers can use the results.

| Workflow | When it runs | Result |
| --- | --- | --- |
| [PR Tests](../.github/workflows/pr-tests.yml) | PR opened, reopened, updated with new commits, or marked ready for review. Also available manually. | Functional test status, failure logs and a cycle validation report |
| [PR Labels](../.github/workflows/pr-labels.yml) | PR lifecycle events, review requests, [queue commands](#queue-commands) in conversation comments, completion of PR Tests, hourly and manual runs | Updates review queue labels or previews changes in the run summary |
| [PR Stale](../.github/workflows/pr-stale.yml) | Daily at 03:32 UTC or manually | Warns authors of inactive PRs and closes them after a further 14 days without activity |

The PR workflows target `flash`. Opening or pushing to a draft can still
start **PR Tests**. Drafts stay out of the review queue.

## PR Tests

GitHub groups automatic runs by PR number. A new run cancels queued and
in-progress runs in the same group, even when a draft becomes ready for
review without a new commit. Manual runs and re-runs use the workflow run
ID instead, so re-running an older commit leaves the current PR tests running.

`plan-tests` runs the [PR Labels tests](#testing-pr-labels) and the SASS
regression and determinism gate unit tests (`test_sass*gate.py`) in separate
steps before building the two job matrices. The functional and performance
jobs can then run in parallel.

| Jobs | What to check |
| --- | --- |
| `func-tests` → `verify-status` | The [functional jobs](../tests/ci/jobs.toml) run in containers. `verify-status` passes only when the functional matrix succeeds. |
| `perf-tests` → `cycle-validation-report` | The [performance cases](../tests/ci/perf/cases.toml) compare simulated cycles with reference measurements. These results are informational and do not affect `verify-status`. |

Cancellation can leave a run without a cycle validation report. The required
`verify-status` job uses `always()` to check the functional matrix result
even if the matrix failed, was skipped or was cancelled.

If `verify-status` fails, inspect `plan-tests` and the failed matrix jobs.
When the simulation test step fails, the job writes a failure summary and
uploads the available logs. To inspect the current functional jobs and the
tests selected for one job, run the [CI planner](../tests/ci/planner.py)
from the repository root. For example, SM120 has separate core, integration
and TMA jobs.

```bash
python3 tests/ci/planner.py list-jobs
python3 tests/ci/planner.py plan --job sm120-tma
```

## PR Labels

Maintainers can filter their queue with `is:open is:pr draft:false label:needs-review`.
The workflow manages two mutually exclusive queue labels. The same rules
apply to all PRs targeting `flash`, regardless of when they were opened.

| Queue label | Who acts next |
| --- | --- |
| `needs-review` | A maintainer reviews, decides, approves a workflow run or merges the PR. An approved PR waiting for merge stays here. |
| `needs-author` | The author answers a question, addresses requested changes or fixes a functional failure. |
| Neither | The PR is a draft, closed or merged. |

The [PR Stale](#pr-stale) workflow can add a separate `stale` warning
alongside `needs-author`. **PR Labels** preserves that warning while the PR
stays in the author queue and removes it when the PR returns to review,
becomes a draft, closes or merges. Other labels are left untouched.

### Dependencies and review

Keep dependent PRs in **Draft** and link the prerequisite in the description.
Once the prerequisite is resolved, mark the PR **Ready for review**.

A maintainer's **Request changes** puts the PR in `needs-author`. New
commits, ordinary replies and passing tests leave that request in place.
After addressing the feedback, use **Re-request review** or `/needs-review`.
Anyone with permission can request review from the original reviewer,
another reviewer or a team.

### Queue commands

Put a command on its own line in the PR conversation or in the summary of
a **Comment** review. You can include an explanation in the same message.

| Command | Who can use it | Effect |
| --- | --- | --- |
| `/needs-author` | Maintainers | Ask the author to respond. The [14 + 14 day inactivity policy](#pr-stale) applies. |
| `/needs-review` | PR author or maintainers | Hand the PR back for review, subject to [CI status](#how-ci-affects-the-queue). |

Maintainers need write access or higher. The workflow ignores bots, inline
review threads, quoted commands, code blocks and messages containing both
commands. A maintainer can ask for clarification like this.

```text
Could you explain how you chose this latency?

/needs-author
```

On each sync, the latest valid command, maintainer decision or review
request determines whose turn it is. A later approval or review request
ends the wait for the author. Dismissed reviews do not count. Post a new
command to change turns. Editing a comment preserves its original timestamp.
Commands only change the queue. They do not request a specific reviewer
or dismiss a blocking GitHub review.

### How CI affects the queue

An outstanding change request or `/needs-author` takes priority. Otherwise
the latest **PR Tests** run for the PR's current source repository, branch
and commit determines the label. The workflow waits for the entire
PR-triggered run to finish before using its test results. Runs started
with `workflow_dispatch` and performance results do not affect the label.

| Functional test status | Queue label |
| --- | --- |
| No run yet, queued or running | Keep the current label. New PRs start in `needs-review`. |
| Waiting for workflow approval on a fork | `needs-review` |
| `Check SASS medium regression gate` or `Run simulation tests in container` failed | `needs-author` |
| `verify-status` passed | `needs-review` |
| Checkout, image preparation or another workflow problem | `needs-review` |

For a test failure alone, passing the tests on a new commit returns the PR
to the review queue automatically. An environment error inside the simulation
step can look like a test failure. Check the job logs to confirm the cause.
If a failed run has no job details, the PR returns to `needs-review` for
investigation. The label alone does not imply that CI passed.

### When labels update

**PR Labels** runs when a PR opens, reopens, closes, receives commits or
changes draft status. Adding or removing a review request also triggers a
run, as does completion of a PR-triggered **PR Tests** run. The workflow
uses GitHub metadata from the base repository. It never checks out PR code
or downloads artifacts from the PR.

Posting a new conversation comment with a command triggers a check of that PR.
Submitting or dismissing a review alone does not trigger a run. Commands in
**Comment** reviews take effect at the next sync. At 17 minutes past each
hour, the workflow checks all open PRs and removes leftover queue labels
from closed PRs. GitHub may delay scheduled runs.

Automatic runs apply label changes directly. To preview changes, run
**PR Labels** manually on `flash` with `dry_run` enabled (the default).
Enter a PR number or leave it blank for all open PRs. The run summary shows
the proposed labels and reasons. Disable `dry_run` to apply changes to the
same selection.

### Testing PR Labels

The `Check PR label automation` step runs the [label tests](../tests/ci/test_pr_labels.js)
against the script in `pr-labels.yml` with mocked GitHub API responses. The tests
check PR lifecycle events, CI results, review handoffs, command permissions
and stale warnings. They also check that dry runs and decisions based on
an outdated PR head make no writes.

Run the same checks locally from the repository root with Node.js 18 or later.
No package installation, GitHub credentials or simulator build is required.

```bash
node --test tests/ci/test_pr_labels.js
```

## PR Stale

The daily run uses [actions/stale](https://github.com/actions/stale) to
check open, non-draft PRs labeled `needs-author`. The same deadlines apply
to `/needs-author`, requested changes and failed functional tests. PRs with
`needs-review`, PRs without `needs-author`, drafts, locked PRs and issues
are exempt.

1. After **14 days without activity**, the workflow posts a reminder and
   adds `stale`. Even a long-inactive PR gets the full warning period.
2. After **another 14 days without activity**, it posts a closing comment
   and closes the PR. It leaves the source branch intact. Authors can
   reopen the PR or ask a maintainer to reopen it when ready.

The timer uses GitHub's last update time. Comments and label changes can
reset it, including updates from maintainers. If you need more time,
comment on the PR. The next daily check removes the warning after renewed
activity. A comment alone leaves a pending change request in place.

**PR Stale** creates the `stale` label on its first live run if needed.
Let the workflow apply it so that each warning includes a reminder.
The action filters by label across the repository. If an eligible PR
targets a branch other than `flash`, the workflow stops before processing
any PRs and lists the affected PR numbers in the log.

To preview the daily check, run **PR Stale** manually on `flash` with
`dry_run` enabled (the default). Inspect the action log for each decision.
The preview uses the labels already on GitHub. Running **PR Labels** in
preview mode leaves those labels unchanged. Scheduled runs and manual
runs with `dry_run` disabled apply the changes.
