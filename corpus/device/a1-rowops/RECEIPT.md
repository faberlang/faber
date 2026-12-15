# Metal serial versus nested timing receipt — pending operator run

- Device / OS: pending
- Power state and quiet-host conditions: pending
- Serial revision / nested revision / final revision: pending
- Serial baseline, modes 0 and 6 on CPU and Metal: pending (must pass before timing)
- Nested Metal correctness, including fused softmax modes 4 and 5: pending
- Shapes and `faber perf --compare` command for each comparison: pending

| Kernel | Shape | Serial | Nested | Comparison / decision |
| --- | --- | --- | --- | --- |
| rms_stats | pending | pending | pending | pending |
| softmax_max | pending | pending | pending | pending |
| softmax_sum | pending | pending | pending | pending |
| softmax_stats (max and sum) | pending | pending | pending | pending |
| lm_head_lane | pending | pending | pending | pending |
| attn_scores | pending | pending | pending | pending |

On the same quiet Metal host, compare each kernel separately. Revert ties,
regressions, and inconclusive comparisons to serial, update the header, then
rerun correctness on the final selection. A package-wide timing is not a receipt.
