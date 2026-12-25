# Blackwell TCGen05 backend

PTX and SASS adapters share descriptor decoding, operand gathering, numerical
MMA helpers, TMEM storage/fragment mapping, collectors and asynchronous timing.
The assembled implementation is public draft PR #71. See the
[integration review](../../../../docs/features/blackwell-integration-review.md)
for prerequisites, current gates and the distinction between functional
acceptance and hardware calibration.

* [TMEM transfers and copies](../../../../docs/features/blackwell-tmem.md)
* [Dense and block-scaled MMA](../../../../docs/features/blackwell-mma.md)
* [Paired CTA ownership/completion](../../../../docs/features/blackwell-paired-cta.md)
* [Blackwell WS collectors](../../../../docs/features/blackwell-ws-collectors.md)
* [Timing qualification](../../../../docs/features/blackwell-timing-qualification.md)

The owner documents retain versioned extraction evidence. Their older statements
about separate private branches do not describe the assembled draft's status.

Timing options retain legacy defaults unless explicitly selected. The
`SM100_B200` preset enables the documented B200 calibration for both frontends;
`SM100_B200_SASS` separately selects experimental SASS execution and its system
profile. Other architecture presets are unchanged. Functional tests do not
establish accuracy for unmeasured shapes, packed/half-warp TMEM or paired
contention. Rubin/SM107 and research 3D/NoC placement are outside this draft.
