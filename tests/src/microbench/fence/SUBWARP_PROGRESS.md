# Divergent progress regression

`subwarp_progress_bench.cu` runs a bounded two-arm handshake for 16 combinations:
no fence / CTA / SYS / async-proxy fence, either lane-half as writer, and with or
without NANOSLEEP in the polling loop. One arm publishes `started` then waits for
`ready`; its sibling waits for `started` then publishes `ready`. Strictly serial
execution cannot satisfy both arms before the 256-poll limit. All lanes are
checked, and a failed handshake returns a nonzero exit code.

```sh
nvcc -O3 -std=c++17 -arch=sm_120a -cudart shared subwarp_progress_bench.cu -o subwarp_progress_bench
cuobjdump --dump-sass subwarp_progress_bench > subwarp_progress_bench.sass
./subwarp_progress_bench > native-progress.log
```

Run the **same binary** with the simulator's SASS frontend for functional
acceptance. Do not compare the printed clock intervals as a calibrated timing
claim: NANOSLEEP duration and exact NVIDIA sibling selection are not modeled.
Inspect the SASS to distinguish explicit YIELD from NANOSLEEP; source divergence
alone does not establish how the compiler schedules its arms.

Use `--shared-only` for the 12 no-fence/CTA/proxy combinations on the public-base
SASS simulator. The four SYS combinations additionally emit `MEMBAR.SC.SYS`,
`ERRBAR` and `CGAERRBAR`; those instruction forms are outside this shared-fence
repair and require the separate memory-fence feature. All 16 were tested natively
on RTX5090; simulator qualification must label the 12-case subset explicitly.
