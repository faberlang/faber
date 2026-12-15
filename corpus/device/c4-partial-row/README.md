# Partial row write across partitions

This self-contained fixture mirrors Gradus `decode_step.kv_write_row` and its
public `kv_write` wrapper with a `[3, 5]` cache and a five-lane row. Two valid
writes target row 1; the second replaces the first. The wrapper skips
positions `-1` and `3`. Rows 0 and 2 must remain unchanged.

Expected printed values, in row-major order:

```text
0
1
2
3
4
200
201
202
203
204
20
21
22
23
24
```

Run `faber run --device metal --partitions 3 --stats --stats-file <FILE>
corpus/acceptance/c4-partial-row`. It must report two `kv_write_row`
split launches and no first-partition launches for that entry. The row payload
is 20 bytes per launch, moved to two other replicas: 80 data bytes across both
updates. The two 32-byte fault-record combines add 128 moved bytes, for 208
total. `replica_write_bytes` separately includes initial writes of the tensors
and fault arena to the extra replicas.

The expected output is the 15 values in the case's `+++ text stdout` section: host-semantics
output kept as data. The MIR interpreter is not run to check it.

The unchanged Gradus caller is
`faber run --library-home <workspace-root> --device metal --partitions 3
--stats --stats-file <FILE> <workspace-root>/gradus/exempla/kv-row-update`.
It prints rows `0..4`, `100..104`, and `200..204`. Its span stats also report
two split launches, zero first-partition launches, and 208 moved bytes with the
same 80-byte row-data and 128-byte fault-record breakdown.
