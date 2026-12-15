# Grouped sum and count on a device

The four buckets receive values `[2, 3, 4, 5, 6]` by keys `[1, 0, 1, 2, 1]`.
Bucket 3 is unused.

Expected output:

```text
[3.0, 12.0, 5.0, 0.0]
[1, 2, 1, 0]
```

Run on one Metal device with
`faber run --device metal corpus/acceptance/c4-grouped-reduce`, then over three
partitions with
`faber run --device metal --partitions 3 --stats corpus/acceptance/c4-grouped-reduce`.
The partition stats should show one grouped stage-one split and one replicated
stage-two combine per reduction, with no first-partition fallback.
