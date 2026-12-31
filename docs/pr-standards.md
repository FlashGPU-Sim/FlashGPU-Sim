# Pull Request Standards

[Contribution Value](#contribution-value) ·\
[Technical Correctness](#technical-correctness) ·\
[Implementation Completeness](#implementation-completeness) ·\
[Modeling Evidence](#modeling-evidence) ·\
[Validation](#validation) ·\
[Maintainability](#maintainability)

These standards define contributor responsibilities and the quality requirements for merging changes into FlashGPU-Sim.

The same standards apply to all contributions, whether written manually or with AI tools. **Every PR must have an accountable human owner** who is responsible for the code, claims, and reported test results, and can address review feedback substantively. Unsolicited automated or bulk PR submissions are not permitted without prior maintainer approval.

**Submission policy.** Each contributor may have at most **3 open PRs at a time** unless maintainers agree to an exception, such as a coordinated PR stack. Early design discussion is encouraged for substantial architectural changes, cross-module refactors, and breaking changes.

**Applicability.** A contribution must satisfy all standards applicable to its scope and effects. Throughout this document, **must** indicates a requirement, **should** indicates a default expectation that permits justified exceptions, and **encouraged** indicates an optional practice.

Use the [PR Checklist](pr-checklist.md) to prepare your contribution. See [PR Review](pr-review.md) for how reviewers apply these standards.

## Contribution Value

Contributions are evaluated by the value they bring to the project. The categories below may overlap and are not exhaustive.

| Category                  | Description                                                                                           |
| ------------------------- | ----------------------------------------------------------------------------------------------------- |
| **Correctness**           | Correcting behavior that violates a specification or an established project requirement.              |
| **Compatibility**         | Extending the range of supported software and hardware.                                               |
| **Modeling Fidelity**     | Improving how faithfully the simulator represents the behavior or performance of the target hardware. |
| **Simulation Efficiency** | Reducing the wall-clock time or host resources required to run a simulation.                          |
| **Usability**             | Making the simulator easier to use, understand, or configure.                                         |
| **Maintainability**       | Making the project easier to maintain, test, or extend.                                               |

The expected benefit of a contribution should justify its long-term maintenance cost.

For example, introducing an abstraction solely for speculative future use, without serving an existing need or enabling a concrete follow-up, adds maintenance cost without a clear benefit.

## Technical Correctness

### Functional Correctness

Supported programs that are expected to terminate must run to completion. Execution must produce the results, state changes, ordering, synchronization, and data visibility required by the applicable specification or established project behavior.

Changes must preserve existing functionality outside their intended scope. Intentional changes to established functional behavior must be justified and documented.

### Prevent Silent Incorrectness

Implementations must never silently produce incorrect results or falsely report success.

If an unsupported case would affect execution semantics, the implementation must reject it before it produces incorrect results or unintended side effects. The failure must be identifiable through the appropriate error-reporting mechanism, including in release builds.

Timing and performance approximations are acceptable when they meet the [Modeling Evidence](#modeling-evidence) requirements and preserve the required functional semantics.

**Examples of silent errors**

- The parser accepts a PTX rounding modifier, but execution ignores it and uses the default rounding mode.
- A CUDA synchronization call returns success while work it must wait for is still pending.
- The simulator silently substitutes a different data type for an unsupported one, changing the result.

### Safety and Determinism

- **Memory and resource safety** — Changes must not introduce undefined behavior, invalid memory access, data races, or resource leaks across normal or error paths.
- **Simulation determinism** — Changes must preserve established determinism guarantees. Given equivalent inputs, configuration, and initial state, deterministic simulation paths must remain reproducible. Host execution details must not introduce unintended variation in simulated behavior.

## Implementation Completeness

A contribution must deliver the capability it claims through its intended usage path. Required components must be connected, and their outputs or state changes must reach the operations that depend on them.

For example, a configuration parameter that is parsed successfully but never influences the mechanism it controls is incomplete.

### Coverage

Partial support is acceptable when its boundaries are clear and the supported subset delivers a usable capability.

Closely related variants should be covered together when they share an implementation and require little additional development or testing. Significant gaps should have a technical justification, such as different execution semantics, additional hardware investigation, or substantially different validation requirements.

### PR Scope

Each PR should deliver one coherent change that can be reviewed and verified independently once its declared prerequisites are satisfied.

- Closely related implementation, tests, and documentation should stay together.
- Larger changes should be split when each part has a clear purpose and the separation helps development, review, or testing.
- A single implementation should span multiple PRs only when doing so provides a concrete benefit.
- Unrelated features, refactors, and formatting changes should stay separate.

For dependent PRs, follow the [dependency workflow](workflows.md#dependencies-and-review).

### Instruction Support

[Levels of Support](#levels-of-support) · [Common Requirements](#common-requirements) · [PTX](#ptx) · [SASS](#sass)

#### Levels of Support

Support levels describe the resulting capability, including reused implementation paths. They are assessed for each group of instruction forms and may differ across architectures, operand combinations, and execution conditions.

Each level builds on the previous one.

| Level                         | What the implementation provides                                                                                    |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| **L1 — Parsing**              | The frontend recognizes the syntax or decodes the instruction.                                                      |
| **L2 — Functional execution** | Execution produces the expected results and state changes.                                                          |
| **L3 — Timing integration**   | The timing backend accounts for applicable execution resources, dependencies, memory requests, and synchronization. |
| **L4 — Timing modeling**      | The model represents relevant hardware mechanisms with justified parameters and approximations.                     |
| **L5 — Hardware validation**  | Hardware measurements quantify simulation accuracy for the tested cases.                                            |

#### Common Requirements

**L3 is the default requirement for new PTX and SASS instructions and extensions.** Fixes to existing functionality are assessed against the behavior they correct and the capabilities they affect.

At L3 and above, the timing backend must account for the relevant execution effects of each supported form. For example, if a vector load writes four registers, a subsequent read of any of them must respect the load's completion dependency.

An existing timing model or a justified approximation may satisfy L3. Reusing an applicable timing path does not require backend changes or new hardware calibration.

New or modified timing models must meet the [Modeling Evidence](#modeling-evidence) requirements. Claims of hardware accuracy require corresponding [validation](#validation).

Support below L3 may qualify when it provides independent value and unsupported execution modes [fail explicitly](#prevent-silent-incorrectness). Examples include functional execution that enables kernel data-layout verification and decoding infrastructure required for a specific follow-up implementation.

#### PTX

Within its [claimed support level](#levels-of-support), each supported instruction form must conform to the applicable NVIDIA PTX ISA specification, including defined behavior for types, modifiers, predicates, operand combinations, and relevant edge cases. Unsupported forms are subject to the [requirements for preventing silent incorrectness](#prevent-silent-incorrectness).

#### SASS

- **Architecture and form** — Support claims must be limited to the architectures and instruction forms covered by the evidence. A shared mnemonic alone cannot establish equivalent encoding or behavior across architectures.
- **Semantics** — Inferences about undocumented encodings or behavior must have supporting evidence, such as compiler output, hardware observations, or controlled experiments. The assumptions and limits of those inferences must be clear.
- **Native execution** — Each claimed form must be supported on the native SASS path at its declared level. A PTX fallback cannot establish native SASS support.
- **Timing integration** — At L3 and above, functional execution and timing projection must agree on operands, predicates, and execution effects. Native scheduling controls and backend dependency tracking must follow the [timing contract](../src/gpgpu-sim/flash/sass/TIMING_CONTRACT.md) without omitting or double-counting dependencies.
- **Frontend boundaries** — Instruction decoding must remain in the frontend. Shared timing components must consume decoded instruction information through the established interfaces.

### CUDA API Support

CUDA Runtime and Driver API support is assessed by the behavior callers can rely on. The L1–L5 levels apply only to instructions.

- **API behavior** — Supported calls must implement the documented return values, outputs, error handling, and required side effects.
- **Simulator integration** — Queries must reflect the simulated device and its state. Settings must affect the operations they govern, subject to any discretion permitted by the API specification.
- **State consistency** — Runtime and Driver APIs may be implemented independently. When both expose the same resource or property, their results and state changes must agree within the same scope.
- **Resource lifecycle** — Implementations must preserve the rules for creation, use, and destruction, including the lifetime of resources still in use by pending work.
- **Asynchronous operations and timing** — Implementations must preserve stream ordering, synchronization, and data visibility, and account for relevant scheduling and timing effects.
- **Partial support** — Supported options, devices, and execution modes must have clear boundaries. Unsupported cases must [fail explicitly](#prevent-silent-incorrectness).

An entry point that always reports `NotSupported` does not constitute API functionality. Such a change must provide a separate, concrete benefit, such as enabling a tested application fallback or supplying infrastructure required by a specific follow-up change.

### Simulation Efficiency

Behavior-preserving optimizations must maintain functional correctness and simulation consistency, including state and statistics that subsequent operations or simulation results depend on.

Approximate methods that trade accuracy for speed or lower resource use must be opt-in, with the original simulation path available by default. Their assumptions and accuracy trade-offs are subject to [Modeling Evidence](#modeling-evidence) and [Validation](#validation).

## Modeling Evidence

This criterion applies to changes that introduce or modify:

- Hardware models, mechanisms, or modeling assumptions.
- Timing parameters, calibration, or architectural GPU configuration.
- Simulation approximations that trade accuracy for efficiency.

The chosen mechanisms, parameter values, and approximations must have a technical basis. The evidence must support the specific modeling decisions and the scope of the claims made about them.

A fix that only restores an existing model's intended behavior requires no new modeling justification. Reusing an established model qualifies for the same exemption only if its mechanisms, assumptions, and parameter values remain unchanged. Both cases remain subject to [Validation](#validation).

**Examples of supporting evidence**

- Vendor documentation and hardware specifications.
- Research papers and technical studies.
- Hardware microbenchmarks and profiling data.
- Simulation traces and internal simulator statistics.
- Reproducible controlled experiments.
- Theoretical derivations and empirical models.
- Existing models or measurements from related architectures, with justification for their applicability.

The evidence required should reflect the nature of the modeling decision. A documented hardware resource limit may be sufficient to justify a configuration value. An inferred contention mechanism may require controlled experiments.

**Modeling assumptions and limitations**

Measured hardware properties, inferred behavior, and modeling assumptions must be clearly distinguished. Effective parameters and empirical approximations are acceptable when their rationale and limitations are clear.

Related parameters may be derived or calibrated together when their relationship has a technical basis.

**Avoiding overfitting**

Errors in different components can cancel out. A smaller error on one benchmark alone cannot justify a model change.

- Workload-specific or input-specific behavior must have a mechanism or experimental basis that explains the distinction.
- Adjusting unrelated components solely to compensate for modeling errors elsewhere is unacceptable.

## Validation

### Evidence and Scope

Validation must establish the claimed behavior and cover existing functionality that the change could affect. Its scope should reflect the contribution's complexity, impact, and intended use.

Evidence must be reproducible and capable of distinguishing the expected behavior from a plausible failure. Tests must exercise the implementation being evaluated.

For example, correct kernel output alone cannot establish that the timing backend respects a load's completion dependency. A successful fallback can demonstrate compatibility, but neither a fallback nor a skipped test establishes support for an unexecuted path.

Required CI checks must pass. Changes must introduce no unresolved failures in relevant existing tests.

### Regression Coverage

Bug fixes must demonstrate the original failure and the corrected behavior under equivalent conditions.

Bug fixes and new or extended simulator behavior that can be tested independently should have automated regression coverage. Existing tests may satisfy this requirement when they distinguish the expected behavior from a regression.

Changes to test expectations or baselines must have an independent technical justification. Tests must not be weakened solely to make them pass.

When automated testing is impractical, reproducible evidence and an explanation of the limitation are required. Hardware experiments, calibration studies, and large-scale workload comparisons may rely on reproducible experimental methods and results.

Inexpensive, deterministic regression tests that can run in the existing CI environment should be included in the relevant CI test suites.

Tests that require specialized hardware or substantial computational resources may be run manually or on a schedule, provided that the execution procedure is documented and reproducible.

### Comparisons and Accuracy

Comparative claims must use an appropriate reference and comparable experimental conditions.

- **Simulation efficiency** — Performance improvements must be established through measurements of host execution time or resource consumption.
- **Simulation consistency** — Behavior-preserving optimizations must reproduce deterministic functional outputs and affected deterministic simulation metrics exactly. For results permitted to vary, the evidence must establish baseline variation and rule out unexplained systematic differences.
- **Approximate optimizations** — When an optimization trades accuracy for faster simulation or lower host resource use, validation must quantify the accuracy loss relative to full simulation.
- **Hardware accuracy** — Claims of hardware accuracy require corresponding hardware measurements, even when results agree with a previous simulator version.

Model changes need not improve accuracy on every workload. **Every observed accuracy regression must be reported**, including the affected case and its error before and after the change, using the same metric and reference. Contributors are encouraged to investigate possible causes.

For parameters fitted to measurements, validation on cases held out from calibration is encouraged.

## Maintainability

- **Code reuse** — Contributors should reuse existing implementations where practical to avoid repeating the same fixes in multiple places. Different semantics or lifecycle requirements can justify separate implementations.
- **Code organization** — Code should be grouped by function and component responsibility. Components should interact through established interfaces, with clear ownership of shared state and responsibility for its updates. Large implementations should be divided along independently maintainable boundaries where those boundaries exist.
- **Abstractions and dependencies** — New abstractions, configuration options, and dependencies should serve a concrete implementation, compatibility, or maintenance need.
- **Repository hygiene** — PRs must exclude temporary logs, local build products, and unnecessary generated artifacts. Retained artifacts should serve an identifiable build, testing, execution, or reproducibility requirement.
- **Documentation and compatibility** — Contributors should keep affected documentation up to date and explain non-obvious design decisions and assumptions. For changes to interfaces, configuration formats, or defaults, they must document the impact on existing users and any necessary migration steps.

Maintainability concerns must be grounded in concrete risks introduced or aggravated by the contribution. Personal style preferences and equally maintainable alternatives do not constitute violations of these standards.
