# Benchmarking Faber workloads

Before writing a benchmark or evaluating a performance claim, define the useful
work, the correctness check and the hardware limit for that exact workload.
Choose production or research before measuring. Lead with the share of the
theoretical maximum achieved. Include elapsed time and relative speedup for
comparison.

## Grade hardware efficiency

For fixed work, divide the achieved useful rate by the theoretical maximum
rate. Equivalently, divide the theoretical minimum time by the measured time.
Grade the unrounded ratio. To budget a run, divide the theoretical minimum
time by 0.90 in production or 0.80 in research to get the longest time that
still earns yellow.

| Mode | 🔴 Red | 🟠 Orange | 🟡 Yellow | 🟢 Green |
| --- | ---: | ---: | ---: | ---: |
| Production | <80% | 80% to <90% | 90% to <95% | 95% to 100% |
| Research | <60% | 60% to <80% | 80% to <90% | 90% to 100% |

Yellow is the minimum acceptable grade. Investigate red and orange results.
Identify where time went and the next measurement that could confirm the cause.
If the ceiling is unknown, report **unrated** and name the missing evidence.
If the result exceeds 100%, recheck the units, hardware variant, work count,
reuse, timing and assumed ceiling before assigning a grade.

## Establish the ceiling

1. Fix the input shape, precision, required outputs, initial state, concurrency
   and resources available to the workload. Identify the exact hardware
   variant and cite the source of each applicable peak rate.
2. Count the work the result requires. For memory, count necessary bytes at
   the specified memory boundary. For arithmetic, use the peak for the
   required operations, precision and accumulation mode. Include avoidable
   copies, retries and wasted computation in elapsed time only.
3. Divide each required quantity by its peak rate. For overlapping work, take
   the largest time bound after combining demands on shared resources. Add
   durations only for phases that inherently must run in sequence. Check
   whether serialization is required by the workload or introduced by the code.
4. State assumptions and uncertainty. A loose lower bound on time gives a
   conservative efficiency estimate. If uncertainty spans a threshold, show
   the range and identify what would narrow it. Keep sustainable bandwidth,
   vendor libraries and earlier implementations as separate comparisons.
   Do not substitute any of them for theoretical peak.

For example, a projection that reads 4 GB of required packed weights from
memory in 10 ms delivers 400 GB/s of useful weight bandwidth. With a 500 GB/s
hardware peak, that is 80% efficiency, orange in production and yellow in
research. A measured copy benchmark of 420 GB/s puts the same result at
95.2% of sustained copy bandwidth. The hardware grade stays at 80%.

## Match the model to the workload

- **Inference.** Separate load, prefill and decode. For prefill, count new
  tokens and record cached context separately. Account for projection shapes,
  attention, recurrent dependencies, active experts, packed weights, reuse and
  the requested output positions. A streaming weight benchmark alone cannot
  establish the maximum token rate of a complete model.
- **Transport and reactors.** Measure verified payload against usable link
  capacity with required framing. Report operating system limits on handles
  or ports separately as capacity. Track idle wakeups, latency and cleanup
  independently. A parked reactor should consume little processing time.
- **Concurrent execution.** Measure aggregate useful work over a common wall
  interval. Account for shared bandwidth and compute capacity once. Report
  stage grades separately and derive the whole workload's grade from its own
  time bound. Averaging stage percentages can hide a bottleneck.

## Report enough evidence to reproduce the grade

Verify the output independently. Record the toolchain, selected backend,
actual execution path, input, warmup, repetitions, raw timings and spread.
Separate first use from steady state. Exclude failed or incorrect runs from
qualification and report their count. For asynchronous work, time through
completion. Inspect emitted code and the observed dispatch before attributing
a shortfall to hardware.

| Mode | Work and scope | Correctness | Achieved | Theoretical | Efficiency | Grade | Limit |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| Production | 4 GB projection, weight reads | Passed | 400 GB/s | 500 GB/s | 80% | 🟠 Orange | Memory bandwidth |

For this example, yellow requires 450 GB/s or better. Inspect redundant reads
and memory access patterns, then rerun the same input and correctness check.
