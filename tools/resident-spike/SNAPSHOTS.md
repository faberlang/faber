# Four-target snapshot replay

This extends [the resident four-target experiment](FOUR.md) for trusted, single-file console cases on macOS arm64. Use the same checkout, generated artifacts, runtime and binary in every phase. It is a comparison harness. No production cache or source file is updated.

## Running the trial

After preparing the generated dependencies described in [RESIDENT.md](RESIDENT.md), run these commands from the checkout root with GNU awk, split and sort.

```sh
p=tools/resident-spike
bash "$p/four-setup"
bash "$p/build" --features four-way --bin four-way
awk '{print NR-1 "\t" $0}' target/four/list >target/four/jobs
head -128 target/four/jobs >target/four/first128
bash "$p/four-trial" target/four/pilot target/four/first128 10
bash "$p/four-mutations" target/four/controls
bash "$p/four-trial" target/four/all target/four/jobs 10
```

Use fresh output directories. The writer and each consumer run in separate processes. Each mode has its own results.tsv in job order. The combined matrix.tsv reports ISA/CLIF/C/Go verdicts in that order. Missing artifacts remain in the denominator. A writer failure makes the trial return nonzero after reporting the comparisons. Different verdicts are measurements and are reported separately. Inspect prepare.err and per-target stderr before treating outcomes as equivalent. An interrupted worker or invalid analysis count fails verification.

- **save** analyzes each source once. It validates one unqualified, un-widened HIR artifact, then encodes both compact canonical HIR and BFAB v1 with the same canonical payload schema. Both encoders must succeed to publish a key. The CLI and device options are fixed for this cohort.
- **compact** and **bfab** each verify the selected payload and common context, decode with the corresponding canonical reader and reconstruct fresh compiler state. A missing or invalid snapshot never triggers source compilation. The reader uses an absent input path, the saved stdout oracle, carried provider nodes, and the default empty device manifest appropriate to the manifest-free writer. Source qualification and target emission run again. Compilation or execution results are never reused.
- **memory** performs an independent source analysis and runs the four branches directly. The source writer and in-memory baseline are separate measurements. Only the two replay phases require zero new local and library analyses.

## What is persisted

The compact and binary files hold the entry HIR including carried providers. A separate versioned postcard record binds both payload digests to the source path and full source hash, module segments, reader identity, view requirements, scaled contraction evidence and tensor axis maps. The latter two are transient typechecker facts indexed by expression ID. The content-addressed reader images are shared across cases. These extra files are part of this experiment. The wire schemas are unchanged. Never use a context with a different tree. Only replay locally generated artifacts in the same environment. The digests detect accidental corruption, they do not authenticate a producer.

The default is offline replay of an explicit snapshot. Set FOUR_VERIFY_SOURCE=1 for a conservative whole-file freshness check. It also invalidates edits to embedded expected output. It does not track external dependencies, toolchain changes or all product configuration. FOUR_OMIT_PROOFS=1 is a negative control for the transient proof tables. FOUR_TRACE=1 prints additional diagnostic and CLIF routing information. Keep these settings unset for comparisons.

## Timings

Each write.tsv records compact bytes, BFAB bytes, context bytes, then microseconds spent preparing the common snapshot, encoding compact, encoding BFAB, and writing the whole record including the preceding work. Each read.tsv records microseconds for reading and verifying context and payload, decoding, reconstructing the module, linking carried providers, then total elapsed. These are per-entry intervals. Summing across workers counts overlapping time. The mode logs give process wall times including startup and reporting. Compare source bytes and runtime output as well as aggregate pass counts. The writer times both encoders in fixed order. Measure release builds and alternate the ordering before making a production transport decision.

For a smaller diagnostic pass, `bash tools/resident-spike/four-snapshots carried <new-dir> <jobs> 2` builds the provider graph from the live entry. Substitute `artifact` to first project and reload a typed in-memory HIR artifact without either wire codec, restoring the same additional proof maps. Both controls perform one source analysis per input. A divergence shared by the artifact and both wire runs can therefore be detected independently of encoding and decoding.

## Associated sizes and grouped reductions

For a focused replay, select the entries listed below from a matching single-file trial. The first five need associated-size witnesses. The last two check that a range-refined coordinate copy and a direct coordinate return get the same grouped-reduction admission.

```sh
p=tools/resident-spike
d=target/four
awk -F '\t' '$2 ~ /\/(projection-infer-explicit-size|projection-infer-unique|projection-infer-tensor-alias|assoc-size-projection-run-static|assoc-size-projection-run-runtime|exact-axis-sum|generic-axis-extrema)\/main.fab$/' "$d/jobs" >"$d/affected"
test "$(wc -l <"$d/affected")" -eq 7
for mode in memory carried artifact compact bfab; do
  FOUR_TRACE=1 bash "$p/four-snapshots" "$mode" "$d/check-$mode" "$d/affected" 2 "$d/all/save"
  cut -f1,5-9 "$d/check-$mode/results.tsv" >"$d/$mode.verdicts"
  diff "$d/memory.verdicts" "$d/$mode.verdicts"
  awk -F '\t' '$5 != 4 || $7 != "pass" {exit 1}' "$d/check-$mode/results.tsv"
done
```

Trace mode writes HIR before and after qualification, MIR and type tables into the case directory. The carried control can set FOUR_DROP_RANGES=1 to clear transient expression ranges. The artifact control can set FOUR_RESTORE_RANGES=1 to restore those ranges from the exact live source analysis. These are in-memory diagnostic controls. The snapshot reader continues to treat omitted ranges as unknown. It never trusts serialized range claims for this proof.
