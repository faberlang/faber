# Invalid grouped-reduction key

The output has four buckets, but the second key is `4`. A Metal run must
finish the grouped collective, deliver the fatal device index fault, and exit
with `E_DEVICE_KERNEL_FAULT`. It must not hang at a workgroup barrier or
silently alias another bucket.

Run on three Metal partitions with a bound:
`gtimeout 60 faber run --device metal --partitions 3 corpus/acceptance/c4-grouped-reduce-invalid`.
