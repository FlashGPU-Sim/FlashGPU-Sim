# Contributing to FlashGPU-Sim

Thank you for your interest in contributing to FlashGPU-Sim!

## Before You Start

- Search existing [issues](https://github.com/FlashGPU-Sim/FlashGPU-Sim/issues) and [pull requests](https://github.com/FlashGPU-Sim/FlashGPU-Sim/pulls) to avoid duplicate work.
- For substantial architectural changes, cross-module refactors, or breaking changes, consider opening an issue to discuss the design first.
- Review the [PR Standards](docs/pr-standards.md) for contribution requirements and submission policies.

You are responsible for your code, claims, and reported test results, including contributions developed with AI assistance. Unsolicited automated or bulk PR submissions require prior maintainer approval. Each contributor may have at most **3 open PRs at a time** unless maintainers agree to an exception, such as a coordinated PR stack.

## Submitting a Pull Request

1. Create a branch from the latest `flash` branch.
2. Implement and validate your changes.
3. Use the [PR Checklist](docs/pr-checklist.md) to prepare your contribution.
4. Open a PR targeting `flash` and complete the [PR template](.github/PULL_REQUEST_TEMPLATE.md).

Keep each PR focused on one coherent change. Link related PRs and explain any dependencies and intended merge order. Keep dependent PRs in **Draft** until their prerequisites are resolved.

For simulator development, see the [build instructions](README.md#quick-start) and [testing guide](tests/README.md).

## After Submission

We use two labels to coordinate PR reviews and indicate who needs to act next.

| Label | Meaning |
|---|---|
| `needs-review` | Waiting for a maintainer to review, approve, or merge the PR. |
| `needs-author` | Waiting for you to answer a question, address requested changes, or resolve test failures. |

### Responding to Feedback

Address review feedback by updating the existing PR or explaining your reasoning.

When your PR is ready for another review, use either of the following methods.

- **Re-request review** through GitHub.
- Post **`/needs-review`** on its own line in a new PR conversation comment.

```text
I added the missing regression test.

/needs-review
```

Pushing new commits or replying to comments alone does not return the PR to the review queue after a maintainer has requested changes or a response.

### Resolving CI Failures

If your PR is labeled `needs-author` solely because of a functional test failure, passing the tests on a new commit automatically returns it to `needs-review`. No command is needed.

### Inactive Pull Requests

PRs labeled `needs-author` receive a reminder after **14 days of inactivity** and are automatically closed after another **14 days** without activity.

If you need more time, leave a comment on the PR. Draft PRs are exempt.

See [PR Review](docs/pr-review.md) for the review process and [Workflows](docs/workflows.md) for CI, queue commands, and automation details.
