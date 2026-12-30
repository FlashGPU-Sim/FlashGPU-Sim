# Pull Request Checklist

## How to Use This Checklist

1. Start with [General Requirements](#general-requirements). A PR can span
   several [Contribution Value](pr-standards.md#contribution-value) categories.
   This checklist uses **Bug Fix** for *Correctness* and keeps the other
   category names unchanged.
2. If your PR affects PTX, SASS, or CUDA APIs, also follow the
   [Change-Specific Checklists](#change-specific-checklists) for the applicable
   instruction support levels or API behavior.

See the [PR Standards](pr-standards.md) for requirements and allowed exceptions.

| Section | What it covers |
| --- | --- |
| [PR Description](#pr-description) | What to write in the [PR template](../.github/PULL_REQUEST_TEMPLATE.md). |
| [PR Contents](#pr-contents) | What to include in the diff (code, tests, configuration, and documentation). |
| [Self-check](#self-check) | What to verify yourself (no written response needed; do not paste this checklist into the PR). |

## General Requirements

### PR Description

Keep the description self-contained. Summarize key findings in the PR and
link to detailed evidence. If several checks use the same evidence, report it once.

#### Motivation

- [ ] Explain the practical impact of the current limitation.
  - **Bug Fix** — Describe the problem, including the triggering conditions,
    expected behavior, actual behavior, and root cause.

#### Changes

- [ ] Explain how the implementation addresses the problem in [Motivation](#motivation).
  For changes across components, trace how data or control passes between them.
  Explain any trade-offs.

#### Modeling Evidence

Use the [modeling criteria](pr-standards.md#modeling-evidence) to determine
whether this section applies.

- [ ] Connect each modeling decision to its source, observation, or derivation.
  Distinguish hardware measurements from inferences and modeling assumptions.
  For each new or changed parameter, including those in GPU configurations,
  give its meaning, source, and units where applicable.
  - **Modeling Fidelity** — For calibration, explain how you fitted the
    parameters to the measurements.
- [ ] Identify the architectures and conditions the evidence covers, the limits
  of that evidence, and any effects the model omits or simplifies.
  - **Simulation Efficiency** — For approximate optimizations, explain
    how the simplification affects accuracy.

#### Scope and Limitations

- [ ] Identify the affected users, workloads, or configurations. Give or link
  to migration steps for changes to interfaces, configuration formats, or defaults.
  - **Compatibility** — Describe the supported subset, explain
    [significant gaps](pr-standards.md#coverage) among related variants,
    and state how users encounter those limits.
  - **Modeling Fidelity** — If GPU settings change, name the target GPU
    and the affected configurations.
  - **Simulation Efficiency** — Identify when the optimized path runs and
    when the original path still applies.

#### Validation

- [ ] Give reviewers a way to [reproduce the results](pr-standards.md#validation).
  For simulator changes, give or link to the revisions, configurations,
  inputs, and commands used. If automated regression testing is impractical,
  explain why and provide reproducible evidence.
  - **Simulation Efficiency** — Include the host, build settings, thread
    count, workload, and measurement window.
- [ ] Show which checks exercised the change, what you expected, and what
  you observed. Identify gaps in coverage. Justify changes to test expectations
  or baselines independently of the new output.
  - **Bug Fix** — Show the failure on the base revision and the corrected
    behavior under the same [triggering conditions](#motivation).
  - **Compatibility** — For fallback support, show how the application
    reached the fallback and what it did.
  - **Modeling Fidelity**
    - For new hardware mechanisms, show a focused case that exercises the
      mechanism and report its effects on relevant workloads where applicable.
    - For timing models and calibration, compare results before and after
      the change, holding other settings fixed. If no meaningful baseline
      exists, explain why and identify the reference used instead.
  - **[Simulation Efficiency](pr-standards.md#simulation-efficiency)** —
    Compare host wall-clock time or resource use before and after the change.
    - For behavior-preserving optimizations, show exact agreement for
      deterministic outputs and affected deterministic simulation metrics.
      For results permitted to vary, establish baseline variation and rule
      out unexplained systematic differences.
    - For approximate optimizations, explain the approximation in
      [Modeling Evidence](#modeling-evidence) and quantify the accuracy trade-off
      against full simulation on the same inputs.
  - **Maintainability**
    - For refactoring, identify the affected interfaces and show how you
      checked that their behavior was preserved.
    - For tests or infrastructure, identify affected tests, jobs, or workflows
      and show how you verified them, including relevant failure paths.
- [ ] For comparisons, identify the reference and use comparable inputs,
  settings, and measurement windows. For each observed accuracy regression,
  report the affected case and its before-and-after errors using the same
  metric and reference.
  - **Modeling Fidelity** — For hardware accuracy claims, provide the
    reference measurements and explain how you computed the error.

#### Related Issues and PRs

- [ ] Explain how this PR relates to linked work, if any. For a
  [PR series](pr-standards.md#pr-scope), explain the split, each PR's
  contribution, and the dependencies. Identify any superseded PRs and
  what still needs to land separately.

### PR Contents

- [ ] Include the implementation and any configuration or build changes needed to use it.
- [ ] Where practical, add [automated regression tests](pr-standards.md#regression-coverage)
  for fixes and independently testable new or extended simulator behavior
  unless existing tests already cover the change. For a fix, verify that
  the test catches the original failure. Test timing or dependencies
  directly when a regression could leave functional output unchanged.
- [ ] Document non-obvious design decisions and update affected guides.
  For changes to interfaces, configuration formats, or defaults, document
  the impact on existing users and any migration steps. Give each new
  configuration option's purpose, scope, default, and units where applicable.
  - **Simulation Efficiency** — For approximate optimizations, document
    how to enable the approximation and how to run the original simulation.
- [ ] Remove unrelated changes, temporary logs, local build products, and
  generated files that serve no build, testing, execution, or reproducibility need.

### Self-check

- [ ] Verify the change through its intended entry point. Trace simulator
  results and state changes to the operations that depend on them.
  - **Bug Fix** — Exercise related paths that share the fixed logic.
  - **Compatibility** — For unsupported cases that affect execution, verify
    that release builds report the error before incorrect results or
    unintended side effects occur.
  - **Modeling Fidelity** — If a GPU configuration changed, load it and verify
    that resource limits or simulated behavior reflect the new values.
  - **Simulation Efficiency** — Check functional results with the optimization
    enabled. For approximate optimizations, verify that the original path
    remains the default and the approximation requires explicit opt-in.
  - **Usability** — For documentation, verify commands, examples, and links.
    Preview the rendered pages and check navigation.
- [ ] Confirm that tests reach the intended path and can detect a regression.
  Check for unintended skips or fallbacks. If host concurrency changes,
  verify that scheduling preserves deterministic results.
  - **Modeling Fidelity** — For calibration, consider testing fitted
    parameters on cases held out from calibration to assess generalization.
- [ ] Check [component boundaries](pr-standards.md#maintainability), opportunities
  to reuse existing logic, and who owns and updates shared state. Check
  resource cleanup on both success and failure when ownership changes.
- [ ] Check for unresolved prerequisites before requesting review. Keep
  dependent PRs in [Draft](workflows.md#dependencies-and-review) until
  their prerequisites are resolved.
- [ ] Before merge, confirm that required CI checks pass and the change
  introduces no unresolved failures in relevant existing tests.

## Change-Specific Checklists

Use the checks for the interfaces your PR touches, including fixes to existing support.

### Instruction Support

**PR Description**

- [ ] In [Scope and Limitations](#scope-and-limitations), identify the affected
  architectures, execution modes, data types, modifiers, and operand forms.
  Group new or extended forms by [support level](pr-standards.md#levels-of-support).
  - **Below L3** — Explain the independent benefit and the impact of missing
    functionality. Show the diagnostic for unsupported execution modes.
- [ ] In [Validation](#validation), show results through the claimed level.
  For fixes to existing support, focus on the [affected capabilities](pr-standards.md#common-requirements).
  - **L3 and above** — Show how you verified timing integration. If you
    reused a timing path, identify it and explain why it covers the affected forms.

**Self-check**

- [ ] Compare affected forms against a reference at the applicable support
  levels. Test edge cases through the intended frontend and verify that
  unsupported combinations affecting execution fail explicitly.
  - **L1 and above** — Check parsing or decoding.
  - **L2 and above** — Check functional results and state changes. For memory
    operations, check addresses, address spaces, access widths, direction,
    and active lanes. For synchronization, verify when dependent work can resume.
  - **L3 and above** — Check execution resources, latency, issue interval,
    and source and destination dependencies, including implicit operands
    and vector components.

#### PTX

**PR Description**

- [ ] Link the NVIDIA PTX ISA section defining the [forms you support](pr-standards.md#ptx).

#### SASS

**PR Description**

- [ ] Identify the target SM and mnemonic. Distinguish forms that share a
  mnemonic by encoding or operands. Include the encoding when interpreting
  raw fields and explain the basis and limits of each [inference](pr-standards.md#sass).
  - **New forms** — Consider including disassembly with the tool version and command.
  - **End-to-end claims** — Show the [active SASS mode](sass-frontend.md#enable-sass-execution)
    and evidence that the kernel executed the target form on the native path.

**PR Contents**

- [ ] Keep generated SASSIR out of the repository. No cubin attachment is required.

**Self-check**

- [ ] Verify the affected behavior on the native SASS path.
  - **L2 and above** — Check predicates, uniform registers, register pairs,
    and inactive lanes where applicable.
  - **L3 and above** — Check the handoff to `warp_inst_t` and native scheduling
    controls under the [timing contract](../src/gpgpu-sim/flash/sass/TIMING_CONTRACT.md).

### CUDA API Support

**PR Description**

- [ ] Link the applicable NVIDIA Runtime or Driver API reference and describe
  what callers can rely on.
  - **[Symbol-only changes](pr-standards.md#cuda-api-support)** — Show in
    [Validation](#validation) that the symbol resolves and the call returns
    the expected error. Demonstrate the compatibility benefit or identify
    the specific follow-up that requires the symbol.
  - **Implemented calls** — Identify supported options, devices, and execution
    modes. Explain any omitted timing effects and their impact on results.

**Self-check**

- [ ] Verify the behavior callers observe at each affected entry point.
  - **Symbol-only changes** — Check symbol resolution and the expected error.
  - **Implemented calls** — Exercise successful calls, invalid inputs, and
    unsupported options. Check return codes, outputs, and side effects.
    - Trace state across calls. Compare queries with simulated state and
      exercise an operation controlled by each changed setting. Check agreement
      when Runtime and Driver APIs expose the same state.
    - Check resource creation, use, and destruction, including pending work
      that outlives a handle.
    - For asynchronous operations, verify stream ordering, synchronization,
      and when dependent work can observe the result.
