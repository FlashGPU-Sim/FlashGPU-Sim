# ldmatrix/stmatrix Support

FlashGPU-Sim models shared-memory matrix loads into register fragments and
stores from register fragments back to shared memory.

## Validated Variants

Integration tests cover both `ldmatrix` and `stmatrix` for:

| Shape and element width | Matrix count | Transpose |
| --- | --- | --- |
| `m8n8.b16` | `x1`, `x2`, `x4` | No |
| `m8n8.b16` | `x1` | Yes |
| `m8n16.b8x16.b6x16_p32` / `.b4x16_p64` | `x1`, `x2`, `x4` | No |
| `m8n16.s8.s4` | `x1`, `x2`, `x4` | No |
| `m16n16.b8` / `.b8x16.b6x16_p32` / `.b4x16_p64` | `x1`, `x2` | Yes (mandatory) |

The transpose path also accepts `x2` and `x4`, but those combinations are not
covered by the current integration tests. Other shapes and element widths
are outside this documented support scope.

## Memory and Execution

These are warp collective instructions. The `.aligned` qualifier requires
converged execution; it does not imply a 128-byte address alignment. For
`m8n8.b16`, row fragments require natural 16-byte alignment. The simulator
does not validate address alignment; the integration tests use aligned shared
storage.

Non-transpose transfers access two adjacent `b16` elements per lane together;
transpose transfers access the two elements separately.

For the wide shapes a group of four consecutive lanes loads one
16-element row (lane % 4 selects four consecutive columns). `.m8n16`
uses the group index as the row and one destination register per
matrix; `.m16n16` loads rows group and group+8 into two registers per
matrix. Row addresses come from lanes `matrix*rows + row`. Packed
source rows are little-endian contiguous: `.b6x16_p32` is 16 6-bit
elements in a 16-byte row, `.b4x16_p64` is 16 nibbles in a 16-byte
row, and `.s4` is 16 signed nibbles in 8 bytes, sign-extended to
`.s8`. `.trans` reads fragment element (row, col) from source row
col, element index row. `stmatrix` has no wide shapes and rejects
them. Timing and shared
memory contention follow the selected configuration's matrix-transfer and
shared-memory controls.

See [matrix execution controls](../../../configs/README.md#matrix-execution).
Run the validated cases from the repository root:

```bash
./tests/run_tests.py run --arch sm120 --group integration '*Matrix*'
```

Coverage is defined in
[`ldst_matrix_test.cu`](../../../tests/src/integration/ldst_matrix_test.cu).
