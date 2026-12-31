# Pull Request Checklist

## How to Use This Checklist

1. Start with [General Requirements](#general-requirements). Some items include
   additional guidance for specific categories. The bold labels match the
   categories in [Contribution Value](pr-standards.md#contribution-value),
   with Bug Fix standing for *Correctness*. Use all that apply to your PR.
2. If your PR affects PTX, SASS, or CUDA APIs, also follow the
   [Change-Specific Checklists](#change-specific-checklists) for the applicable
   instruction support levels or API behavior.

See the [PR Standards](pr-standards.md) for requirements and allowed exceptions.

| Section | What it covers |
|---|---|
| [PR Description](#pr-description) | What to write in the [PR template](../.github/PULL_REQUEST_TEMPLATE.md). |
| [PR Contents](#pr-contents) | What to include in the diff (code, tests, configuration, and documentation). |
| [Self-check](#self-check) | What to verify yourself. No written response is needed. Do not paste this checklist into the PR. |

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
- [ ] Describe any changes to timing mechanisms or modeling assumptions,
  including those introduced as side effects of other changes.

#### Modeling Evidence

See [Modeling Evidence](pr-standards.md#modeling-evidence) for applicability
and examples of supporting evidence.

- [ ] Explain how the evidence supports each modeling decision.
  Distinguish measurements, inferences, and assumptions.
  A concise technical rationale may be sufficient for minor modeling changes,
  particularly when direct hardware measurements are impractical.
- [ ] Give the meaning, source, and units of new or changed parameters,
  including GPU configuration values, where applicable.

#### Scope and Limitations

- [ ] Identify the affected workloads, configurations, or interfaces.
  For architecture-specific changes, identify the target GPU models or
  SM architectures and any impact on other GPUs. Give or link to migration
  steps for changes to interfaces, configuration formats, or defaults.
  - **Compatibility** — Describe the supported subset, explain
    [significant gaps](pr-standards.md#coverage) among related variants,
    and state how users encounter those limits.
  - **Modeling Fidelity** — Identify the architectures and conditions the
    modeling evidence covers, its limits, and any effects the model omits or simplifies.

#### Validation

- [ ] Give or link to the tests, workloads, configurations, inputs, and
  commands needed to [reproduce the results](pr-standards.md#validation)
  (if automated regression testing is impractical, explain why).
- [ ] Describe what you tested, the expected and observed results, and any
  gaps in coverage. Justify changes to test expectations or baselines
  independently of the new output.
  - **Bug Fix** — Show the failure on the base revision and the corrected
    behavior under the same [triggering conditions](#motivation).
  - **Modeling Fidelity** — Compare simulation results (such as cycles or
    error) before and after the change under equivalent conditions. If no
    meaningful baseline exists, explain why and identify the reference used instead.
  - **[Simulation Efficiency](pr-standards.md#simulation-efficiency)** —
    Compare host wall-clock time or resource use before and after the change.
    - For behavior-preserving optimizations, demonstrate exact agreement
      for deterministic outputs and affected deterministic simulation metrics.
      For results permitted to vary, establish baseline variation and rule
      out unexplained systematic differences.
    - For approximate optimizations, quantify the accuracy trade-off
      against full simulation on the same inputs.
- [ ] For comparisons, identify the reference and use comparable experimental
  conditions. Report each observed accuracy regression with its before-and-after
  errors using the same metric and reference.
  - **Modeling Fidelity** — For hardware accuracy claims, provide the
    reference measurements and explain how you computed the error.

#### Related Issues and PRs

- [ ] For a [PR series](pr-standards.md#pr-scope), explain the split,
  each PR's contribution, and the dependencies. Identify any superseded
  PRs and what still needs to land separately.

### PR Contents

- [ ] Add [automated regression tests](pr-standards.md#regression-coverage)
  for fixes and independently testable new or extended simulator behavior
  unless existing tests already cover the change. For a fix, verify that
  the test catches the original failure. Test timing or dependencies directly
  when a regression could leave functional output unchanged.
  Integrate new regression tests into existing test suites where appropriate.
- [ ] Update affected documentation and explain non-obvious design decisions.
  Document new configuration options and any necessary migration steps.
- [ ] Remove unrelated changes, temporary logs, local build products,
  and unnecessary generated files.

### Self-check

- [ ] Check for unintended skips or fallbacks in tests. Verify that affected
  downstream operations observe the intended results or state changes.
  - **Compatibility** — Verify that unsupported cases affecting execution
    fail explicitly before producing incorrect results or unintended side
    effects, including in release builds. Do not rely on debug-only assertions.
  - **Simulation Efficiency** — For approximate optimizations, verify that
    the original path remains the default and the approximation requires
    explicit opt-in.
- [ ] Check [component boundaries](pr-standards.md#maintainability), opportunities
  to reuse existing logic, and ownership of shared state.
- [ ] Keep dependent PRs in [Draft](workflows.md#dependencies-and-review)
  until their prerequisites are resolved.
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

#### PTX

**PR Description**

- [ ] Link the NVIDIA PTX ISA section defining the [forms you support](pr-standards.md#ptx).

#### SASS

**PR Description**

- [ ] Identify the target SM and mnemonic. Distinguish forms that share a
  mnemonic by encoding or operands. Explain the basis and limits of each
  [inference](pr-standards.md#sass).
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
  - **[Symbol-only changes](pr-standards.md#cuda-api-support)** — Verify symbol
    resolution and the expected error, and demonstrate the compatibility
    benefit (such as a working application fallback) or identify the specific
    follow-up that requires the symbol.
  - **Implemented calls** — Identify supported options, devices, and execution
    modes. Explain any omitted timing effects and their impact on results.
