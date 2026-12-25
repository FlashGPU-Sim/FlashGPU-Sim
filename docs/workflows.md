# GitHub Actions workflows

This guide covers the workflows in [`.github/workflows`](../.github/workflows).
It explains what starts each workflow, what it changes, and how contributors
and maintainers can use the results.

| Workflow | When it runs | Result |
| --- | --- | --- |
| [PR Tests](../.github/workflows/pr-tests.yml) | PR opened, reopened, updated with new commits, or marked ready for review. Also available manually. | Functional test status, failure logs and a cycle validation report |
| [PR Labels](../.github/workflows/pr-labels.yml) | PR lifecycle events, review requests, completion of PR Tests, scheduled and manual runs | Updates review queue labels or previews changes in the run summary |

The PR workflows target `flash`. Opening or pushing to a draft can still
start **PR Tests**. Drafts stay out of the review queue.

## PR Tests

`plan-tests` runs the SASS regression and determinism gate unit tests
(`test_sass*gate.py`) and builds two job matrices. The functional and
performance jobs can then run in parallel.

| Jobs | What to check |
| --- | --- |
| `func-tests` → `verify-status` | The [functional jobs](../tests/ci/jobs.toml) run in containers. `verify-status` passes only when the functional matrix succeeds. |
| `perf-tests` → `cycle-validation-report` | The [performance cases](../tests/ci/perf/cases.toml) compare simulated cycles with reference measurements. These results are informational and do not affect `verify-status`. |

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
The workflow manages two mutually exclusive labels and leaves all other
labels untouched. The same rules apply to all PRs targeting `flash`,
regardless of when they were opened.

| Queue label | Who acts next |
| --- | --- |
| `needs-review` | A maintainer reviews, decides, approves a workflow run or merges the PR. An approved PR waiting for merge stays here. |
| `needs-author` | The author responds to requested changes or fixes a functional failure. |
| Neither | The PR is a draft, closed or merged. |

### Dependencies and review

Keep dependent PRs in **Draft** and link the prerequisite in the description.
Once the prerequisite is resolved, mark the PR **Ready for review**.

When a maintainer requests changes, the PR stays in `needs-author` through
new commits, comments and successful tests. After addressing the feedback,
use **Re-request review**. Anyone with permission can request a review from
the original reviewer, another reviewer or a team. A request that predates
the latest change request does not hand the PR back.

The latest formal decision from a human reviewer with write access determines
whose turn it is. Another maintainer can approve the PR to end the wait for an
author response. Dismissed reviews no longer count. GitHub still enforces
the repository's review and merge requirements independently of the labels.

### How CI affects the queue

An outstanding change request takes priority. Otherwise the latest **PR Tests**
run for the PR's current source repository, branch and commit determines the
label. The workflow waits for the entire PR-triggered run to finish before
using its test results. Manual test runs and performance results do not
affect the label.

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

### When labels update

**PR Labels** runs when a PR opens, reopens, closes, receives commits or
changes draft status. Adding or removing a review request also triggers a
run, as does completion of a PR-triggered **PR Tests** run. The workflow
uses GitHub metadata from the base repository. It never checks out PR code
or downloads artifacts from the PR.

Submitting or dismissing a review alone does not trigger a run. A scheduled
check runs every 30 minutes to review all open PRs and remove leftover
queue labels from closed PRs. GitHub may delay scheduled runs.

Automatic runs apply label changes directly. To preview changes, run
**PR Labels** manually on `flash` with `dry_run` enabled (the default).
Enter a PR number or leave it blank for all open PRs. The run summary shows
the proposed labels and reasons. Disable `dry_run` to apply changes to the
same selection.
