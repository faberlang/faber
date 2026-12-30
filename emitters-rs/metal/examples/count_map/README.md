# Packed count summaries for Metal

`count_map` is an explicit opt-in generator for four verified packed intersection
KIR programs. It emits Metal source to stdout and preflight details to stderr;
it does not change compiler dispatch. Use the ordinary full-score path when
individual scores are needed unless the audit buffer is enabled and consumed.

```sh
cargo run --locked -p faber-emit-metal --example count_map -- \
  --support MIN WIDTH ROWS INPUT.kir WIDTH ROWS INPUT.kir \
  WIDTH ROWS INPUT.kir WIDTH ROWS INPUT.kir > counts.metal
```

`MIN` is a positive support threshold. Each input must contain exactly one
KIR program with canonical Metal or Metal 4 capabilities and a recognized
intersection and packed-score computation. Widths must increase; layouts and
packing must agree. The generator rejects unsupported geometry, expressions,
addressing and arithmetic bounds before emitting source.

The emitted `scheduled_counts` kernel requires non-aliasing feature, event,
summary and audit buffers. Dispatch the reported number of 128-thread groups
for the chosen width. `Geometry.offset` is the base multiplied by width³/16;
`selector` selects the optional feature, with the reported optional count as
the inactive sentinel. Set `audit` to 1 and provide width⁴ `uint` elements to
record packed scores, or set it to 0. Allocate the sizes reported by preflight.
The caller is responsible for valid buffers, choosing a supported geometry,
combining group summaries, and interpreting packed scores. Each summary gives
support and hit sums, eligible count, and the best eligible count, hits and
index; ties prefer greater count then lower index. No eligible item has zero
count in the best fields.

The example tests include self-contained synthetic KIR inputs for four widths.
They decode each input, verify recognition and native Metal population counts,
and mutate the first input to check geometry, admission, mask, offset,
accumulator and store-policy refusals. Each mutation must still decode, so a
parser failure cannot count as a refusal. The offset control checks consistency
across the four plans at generation time.
