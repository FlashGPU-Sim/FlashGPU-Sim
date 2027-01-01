# Pull Request Review

[Review Process](#review-process) ·
[Review Decisions](#review-decisions) ·
[Review Feedback](#review-feedback)

## Review Process

```mermaid
flowchart TD
    initial["Stage 1. Initial Assessment"] --> technical["Stage 2. Technical Review"]
    technical -->|Request changes| revise[Author updates the PR]
    revise --> rereview["Stage 3. Re-review"]
    rereview -->|Blockers remain| revise
    rereview --> approve([Approve])
    technical --> approve
    approve --> finalReview["Stage 4. Pre-merge Review"]
    finalReview -->|New blocker| revise
    finalReview -->|Ready| merge([Merge])
```

The [PR Standards](pr-standards.md) define acceptance requirements and allowed
exceptions. Use the [PR Checklist](pr-checklist.md#how-to-use-this-checklist)
to locate evidence and guide verification. The methods below are examples.
Other approaches that establish the same facts are equally valid.

### Stage 1. Initial Assessment

Start with the author's responses to the
[PR template](../.github/PULL_REQUEST_TEMPLATE.md) and inspect the code as needed.

- **[Contribution Value](pr-standards.md#contribution-value)** — What does the
  PR add to the target branch? Does the benefit justify the maintenance cost
  given existing alternatives?
- **[PR Scope](pr-standards.md#pr-scope)** — Can reviewers assess and test
  the change independently once its prerequisites land? Look for unrelated
  work to split out or closely related code and tests to keep together.
- **Coordination** — Look for [related PRs](pr-checklist.md#related-issues-and-prs),
  including unlinked work by the same author. Compare implementations beyond
  shared prerequisites. Shared files or merge conflicts alone do not establish
  duplication. Ask the author to consolidate fragmented or duplicate work
  and reconcile incompatible changes. When requesting consolidation, identify
  the overlap and what to preserve from each PR. Consider extracting shared
  functionality into a prerequisite PR. When authors propose competing
  solutions, help them agree on an approach before requesting more work.
- **Readiness** — Pause if essential evidence is missing or a recurring flaw
  calls for a broader self-check. For example, several tests for native
  execution may all use a fallback. Give representative findings, explain
  what would let review resume, and identify what remains unreviewed.
  For PRs awaiting workflow approval, approve CI only after initial
  assessment succeeds.

Use [PR Disposition](#pr-disposition) for unresolved design questions,
dependencies, or superseded work.

### Stage 2. Technical Review

Technical review may proceed in parallel with CI execution and failure diagnosis.
All [required CI checks](workflows.md#pr-tests) must pass on the latest revision
before approval or merge.

Compare each [claim](pr-checklist.md#pr-description) with the
[PR contents](pr-checklist.md#pr-contents). Use
[change-specific checks](pr-checklist.md#change-specific-checklists)
and [self-checks](pr-checklist.md#self-check) to guide independent verification
in proportion to risk. Authors need not report each self-check.

| Standard | Review question |
| --- | --- |
| [Contribution Value](pr-standards.md#contribution-value) | Does the implementation deliver the benefit identified in Stage 1? |
| [Technical Correctness](pr-standards.md#technical-correctness) | Does execution preserve required results, ordering, safety, and determinism? |
| [Implementation Completeness](pr-standards.md#implementation-completeness) | Can users exercise the claimed capability through the intended entry point? |
| [Modeling Evidence](pr-standards.md#modeling-evidence) | Have changes to timing mechanisms or modeling assumptions, including unintended side effects, been identified? Are the modeling decisions justified by evidence or technical reasoning proportionate to their impact? |
| [Validation](pr-standards.md#validation) | Do the tests and comparisons exercise the claimed path and expose plausible failures? |
| [Maintainability](pr-standards.md#maintainability) | What concrete maintenance risks does the change introduce or worsen? |

- **Change impact analysis** — Compare the affected execution paths before and
  after the change. Identify which assumptions about state, ownership, ordering,
  or resource usage may no longer hold. Check how these changes affect other
  components, including unchanged code.

  For changes involving complex state management, trace the lifecycle of the
  affected state, including alternative ways it can be stored, transferred,
  restored, or retired. Check whether the operations that depend on it account
  for these possibilities and agree on ownership and lifetime.

  For example, reserving queue capacity earlier may affect backpressure,
  occupancy statistics, and concurrent access to shared counters.
- **Evidence** — Establish the trigger and impact by reproducing the failure
  or tracing a code path that violates a requirement. Where useful, identify
  invariants and design targeted checks that could expose violations.
  If unsure, run a focused test or ask a question. A check you have yet to run
  does not imply that the author omitted required evidence.
- **[Regression coverage](pr-standards.md#regression-coverage)** — Would the
  test catch the original failure for the right reason? Compare both revisions
  or restore the defect in an isolated copy if needed. Check that the suite
  retains coverage for supported behavior and that changes to expectations,
  baselines, or tolerances have independent justification.
- **Maintainability** — When a PR adds or substantially expands a C++ source
  or header file over 1,000 lines, check for duplication or unrelated
  responsibilities. Length alone never blocks approval.
- **Review coverage** — After finding a blocker, check related paths for similar
  defects and continue through all applicable standards.

  Assess coverage by the distinct behaviors exercised and the outcomes
  verified. Consider whether repeated operations, different execution orders,
  or interactions with other mechanisms could expose additional failures.
  Check observable results even when execution completes successfully.

  Before reaching a decision, check that the review covers all three areas.

  - The capabilities claimed by the PR.
  - The mechanisms actually changed and their downstream effects.
  - All applicable [PR Standards](pr-standards.md).

  Investigate remaining gaps that could affect the decision. Report known
  blockers together, and revisit [Stage 1](#stage-1-initial-assessment) if
  another PR overlaps.

#### Review Scope and Responsibility

1. Does the PR introduce the issue, make it newly reachable on a supported
   path, or worsen it compared with the base revision?
2. Does the issue prevent the PR from delivering its promised behavior?

An issue is **in scope** if either answer is yes. If both answers are no,
the issue is **out of scope**, even when the PR mitigates an existing defect
without eliminating it. If unsure, compare both revisions under the same conditions.

Use [Review Decisions](#review-decisions) to assess blockers. Limit fixes to
the affected behavior. The author may avoid the faulty path, depend on a
[separate fix](workflows.md#dependencies-and-review), or
[narrow support](pr-standards.md#coverage) while preserving existing functionality.

### Stage 3. Re-review

- **History** — Compare all reviewers' feedback with the author's replies
  and current changes. Accept alternative fixes that resolve the original
  concern. Finish any review left incomplete by a pause.
- **Scope** — Start with changes since the last reviewed revision. Apply
  [Stage 2](#stage-2-technical-review) to affected paths. Review substantial
  rewrites in full.

  If similar defects recur across revisions, reconsider the underlying
  assumptions and examine other paths that rely on them before requesting
  another round of changes.

  Revisit [Stage 1](#stage-1-initial-assessment) if the goal or scope has
  materially changed.
- **Verification** — Recheck prior blockers under the original conditions.
  Look for regressions and lost test coverage. After consolidation, verify
  that the resulting PR preserves the agreed functionality and regression
  coverage from each original PR. Reopen settled questions only when changes
  or [new evidence](#newly-identified-issues) warrant it.

### Stage 4. Pre-merge Review

Check every PR before merging. This can coincide with technical approval.

- **Final assessment** — Review the final change as a whole. Consider repeating
  [Stage 2](#stage-2-technical-review) in full for high-risk changes, extensive
  revisions, or gaps in earlier reviews.
- **Integration** — Maintainers confirm that prerequisites have landed and
  the change is still needed and compatible with the latest target branch.
  Test a local merge as needed. Ask authors to update their branch only for
  concrete integration issues, never solely because it has fallen behind.
- **Merge readiness** — Confirm that the reviewed revision is still current
  and passed all required CI checks. Verify that all blockers are resolved
  and the repository's merge requirements are met.

## Review Decisions

### Blocking Criteria

Apply the [PR Standards](pr-standards.md) to [in-scope findings](#review-scope-and-responsibility).
A confirmed violation of a *must* requirement blocks approval. Accept justified
exceptions to *should* requirements. Missing required evidence can block
approval. Treat *encouraged* practices, personal preferences, and improvements
outside the agreed scope as optional.

A difference from the previous implementation alone does not establish a
regression. When the intent or rationale behind a modeling change is unclear,
seek clarification before treating it as a blocker.

### Review Outcomes

| Outcome | When to use it |
| --- | --- |
| **Approve** | Technical review is complete, applicable standards are met, and prior blockers are resolved. You can include optional suggestions. [Stage 4](#stage-4-pre-merge-review) still applies before merging. |
| **Comment** | You found no blocker but need further review or clarification to decide. State what remains open. |
| **Request changes** | The change is worthwhile and the author can resolve a blocker. Identify the correction or evidence needed. |

If you need an answer before continuing, put `/needs-author` on its own
line in the review summary or PR conversation. Omit it for optional
suggestions. **Request changes** already puts the PR in the author's queue.
After responding, the author can use `/needs-review` or **Re-request review**.
See [Queue commands](workflows.md#queue-commands) for details.

### PR Disposition

Before requesting revisions, consider whether fixing the issues would make
the contribution acceptable.

| Action | When to use it |
| --- | --- |
| **Discuss** | Clarify the benefit, design direction, or coordination with other PRs before requesting a rewrite. |
| **Draft** | For unmerged dependencies, ask the author to [link prerequisites and keep the PR in draft](workflows.md#dependencies-and-review). |
| **Close** | In routine technical review, maintainers may close a PR only in the cases below. Explain why and link any replacement. |

- The target branch already meets the need and the PR adds no value.
- Maintainers confirm another solution fully supersedes the PR.
- Maintainers explicitly decline the proposed direction.
- The author and maintainers agree to close the PR and reorganize or resubmit the work.

Implementation quality or the need for a rewrite alone does not justify
closure. Request changes and [pause review](#stage-1-initial-assessment) if needed.

[Submission policy](pr-standards.md#pull-request-standards) violations and
[automatic closure for inactivity](workflows.md#pr-stale) are handled separately.

### Newly Identified Issues

Apply the [same criteria](#blocking-criteria) even after approval.
Acknowledge any missed blocker and explain changes to earlier conclusions.

## Review Feedback

Keep feedback concise, professional, and actionable. Group related findings
and omit trivial, unrelated comments. Leave implementation details to the author.

When the implementation differs from the PR description, explain the discrepancy.
If the project has a clear preference, state the expected behavior. Otherwise,
ask the author to clarify the intent and resolve the discrepancy.

Adapt this optional template as needed.

```markdown
[Briefly acknowledge the contribution and summarize your assessment.]

[Describe the remaining issues, their impact, and the supporting evidence.
Use a numbered list for multiple independent findings.]

[State the requested changes or additional validation.
Clearly distinguish optional suggestions from required changes.]
```

For approvals, a brief summary of the review and validation results is sufficient.
