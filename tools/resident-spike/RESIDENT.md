# Resident compilation of distinct cases

The spike at 033d8978 runs one compiler process per list. Sixteen compiler threads call the normal package preparation API, lower validated MIR into LIR, and pass sealed LIR directly to the generated ISA provider. Each case retains its own source, analysis, entry point and golden. There is no combined package or per-case compiler command. Frames of Mach-O bytes and diagnostics travel through a pipe in list order. A separate, single-threaded coordinator maps the images while compilation progresses, then starts a local pool of persistent execution workers. Timing includes one invocation per listed case that emits. No CLIF execution fallback.

## Reproduction

Use the existing generated radix-target and current Stage-1 Norma and ISA inputs, as for an ISA-enabled bundle. To regenerate them, use the repository bootstrap tools and a matching Stage-1 compiler. The isolated Rust harness uses the unoptimized dev profile. Run from the lane root on macOS arm64 with GNU awk.

```sh
mkdir -p target/spike
bash tools/resident-spike/build --locked
bash tools/resident-spike/select > target/spike/all
awk 'NR%7==1' target/spike/all | head -256 > target/spike/n256
bash tools/resident-spike/run 16 target/spike/n256 16
bash tools/resident-spike/run 16 target/spike/all 16 >target/spike/scale.out 2>target/spike/scale.err
```

The arguments are compiler threads, list and execution workers. Both samples return nonzero for unavailable or failing cases. The selector is specific to trusted behavior fixtures with console imports and a final text stdout section. It excludes extra sections and several special invocation policies. It is not a full corpus loader. Use only with trusted inputs. No arbitrary filesystem isolation. The two-second worker deadline and post-return output capture suit small outputs only. Compiler failures and unsupported lowering are counted separately from execution mismatches.

## Measurements

| Distinct case paths | Unavailable | Ran | Matched | Failed | Compile and load | Execute and judge |
|---:|---:|---:|---:|---:|---:|---:|
| 61 original supported | 0 | 61 | 61 | 0 | 790 ms | 21 ms |
| 256 sampled | 51 | 205 | 199 | 6 | 3.011 s | 31 ms |
| 1,843 selected | 374 | 1,469 | 1,433 | 36 | 23.800 s | 393 ms |

The large list contains 1,837 distinct file contents, with 1,464 distinct contents among executed paths. Selection time excluded. Total wall time 24.20 s. The largest run used about 1.04 GiB peak RSS as reported by time. Of 180 worker exits, one was signal 5 on inf/decimal-conversion-mixed-error-channel, also observed outside the pool. Expected traps can terminate workers. The coordinator completed the remaining cases.

Approximate summed thread times were 239 s through validated MIR, 19 s lowering to LIR and 25 s in ISA. These overlap. Front-end timings end at the MIR callback and exclude cases that never reach it. No speedup claim against the installed optimized CLI. The first 61 cases were slightly slower than the prior 727 ms nonresident preparation and execution result. A matched-build comparison is needed.

## Failure boundaries

- Three cases stopped during package or MIR preparation. 371 stopped in LIR lowering, including 172 runtime-call-tensor, 89 non-scalar-type, 38 shader-stage-function and 29 place-write-repr-mismatch errors. No object was lost at the loader in the final run.
- The same 36 cases failed in a 97-case reverse-sorted control with a single execution worker. Fifteen also failed with the same-revision control CLI on CLIF-JIT. The other 21 failed with the installed Faber 1.43.0 CLI and the separate ISA plugin built from this checkout. These are different compiler builds. The split identifies reproductions outside the pool, not a definitive root cause for each case.
- In ref-param/mut-writeback, the same-revision CLI also prints 4 instead of 5. Its LIR loads the updated value into v24 but passes the original constant v14 to the formatting import. The installed compiler instead passes the reloaded value. For identical resident LIR, sealed, document and external ISA emission produced byte-identical objects. The issue is visible upstream of native loading. Both optimization settings failed three implied-range examples.
- The first large attempt stalled inside forked compile-time evaluation while other compiler threads were active. Finish the one detected comptime input before starting the pool and avoid holding stdout across compilation. The marker scan is a spike-specific workaround. That evaluator can still fork and use CLIF. Other changes included matching the CLI optimization setting, using the corpus text normalizer, retaining rendered warnings and handling multiple stderr fragments. The experiment does not isolate the contribution of each timing change.

## Diagnostic switches

Set SPIKE_DOCUMENT=1 to pass LIR text instead of sealed LIR, SPIKE_BASIC=1 to use basic ISA optimization, or SPIKE_DUMP to an existing directory to inspect LIR and objects. Omit all three for measurements. The control binary runs the CLI linked to the same compiler crates.

```sh
echo corpus/behavior/ref-param/mut-writeback/main.fab >target/spike/bump
mkdir -p target/spike/sealed
SPIKE_DUMP=target/spike/sealed bash tools/resident-spike/run 1 target/spike/bump 1
tools/resident-spike/target/debug/control run -t clif-jit "$(cat target/spike/bump)"
tools/resident-spike/target/debug/control emit -t lir "$(cat target/spike/bump)"
```
