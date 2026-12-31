//! Ordered contiguous-prefix JSONL streamer and optional `--out-dir` leg splitter.
//!
//! Buffers out-of-order case verdicts from the mesh scheduler and flushes complete
//! cases strictly in manifest input order, followed by per-target summary rows.
//! Leg files match the `<target>.jsonl` layout consumed by
//! `scripta/corpus-legs-compare.py` and `.github/workflows/corpus.yml`.

use super::judge::{CaseVerdict, TargetSummary};
use super::protocol::Tier;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

/// Pure, I/O-free buffer that releases completed case verdicts in manifest order.
pub(crate) struct OrderedJsonlBuffer {
    total_cases: usize,
    targets: Vec<String>,
    target_order: BTreeMap<String, usize>,
    next_emit_index: usize,
    completed: BTreeMap<usize, Vec<CaseVerdict>>,
    summaries: BTreeMap<String, TargetSummary>,
    emitted_cases: usize,
    summaries_emitted: bool,
}

impl OrderedJsonlBuffer {
    #[must_use]
    pub(crate) fn new(total_cases: usize, targets: Vec<String>, tier: Tier) -> Self {
        let mut target_order = BTreeMap::new();
        let mut summaries = BTreeMap::new();
        for (idx, target) in targets.iter().enumerate() {
            target_order.insert(target.clone(), idx);
            summaries.insert(target.clone(), TargetSummary::new(target.clone(), tier));
        }
        Self {
            total_cases,
            targets,
            target_order,
            next_emit_index: 0,
            completed: BTreeMap::new(),
            summaries,
            emitted_cases: 0,
            summaries_emitted: false,
        }
    }

    /// Record all verdicts for `case_index` and drain the contiguous ready prefix.
    pub(crate) fn record_case(
        &mut self,
        case_index: usize,
        mut verdicts: Vec<CaseVerdict>,
    ) -> Vec<CaseVerdict> {
        if case_index < self.next_emit_index || self.completed.contains_key(&case_index) {
            return Vec::new();
        }
        verdicts.sort_by(|left, right| {
            let left_rank = self
                .target_order
                .get(&left.target)
                .copied()
                .unwrap_or(usize::MAX);
            let right_rank = self
                .target_order
                .get(&right.target)
                .copied()
                .unwrap_or(usize::MAX);
            left_rank
                .cmp(&right_rank)
                .then_with(|| left.target.cmp(&right.target))
        });
        self.completed.insert(case_index, verdicts);

        let mut flushed = Vec::new();
        while let Some(case_verdicts) = self.completed.remove(&self.next_emit_index) {
            for verdict in &case_verdicts {
                if let Some(summary) = self.summaries.get_mut(&verdict.target) {
                    summary.record(verdict);
                }
            }
            flushed.extend(case_verdicts);
            self.next_emit_index += 1;
            self.emitted_cases += 1;
        }
        flushed
    }

    /// Return per-target summary rows once every case has been flushed.
    pub(crate) fn take_summaries(&mut self) -> Vec<TargetSummary> {
        if !self.is_complete() || self.summaries_emitted {
            return Vec::new();
        }
        self.summaries_emitted = true;
        self.targets
            .iter()
            .filter_map(|target| self.summaries.get(target).cloned())
            .collect()
    }

    #[must_use]
    pub(crate) fn is_complete(&self) -> bool {
        self.next_emit_index >= self.total_cases && self.completed.is_empty()
    }

    #[must_use]
    pub(crate) fn next_emit_index(&self) -> usize {
        self.next_emit_index
    }

    #[must_use]
    pub(crate) fn buffered_case_count(&self) -> usize {
        self.completed.len()
    }

    #[must_use]
    pub(crate) fn emitted_cases(&self) -> usize {
        self.emitted_cases
    }

    #[must_use]
    pub(crate) fn summary(&self, target: &str) -> Option<&TargetSummary> {
        self.summaries.get(target)
    }

    pub(crate) fn summaries(&self) -> impl Iterator<Item = &TargetSummary> {
        self.targets
            .iter()
            .filter_map(|target| self.summaries.get(target))
    }
}

/// Writes combined JSONL rows to `combined` and optionally splits `<target>.jsonl` leg files.
pub(crate) struct JsonlOutputSink<W: Write> {
    combined: W,
    legs: Option<BTreeMap<String, BufWriter<File>>>,
}

impl<W: Write> JsonlOutputSink<W> {
    /// Construct a combined sink, creating per-target `<target>.jsonl` files when `out_dir` is set.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if `out_dir` cannot be created, a target name is unsafe as a
    /// filename, or any leg file cannot be opened.
    pub(crate) fn new(combined: W, out_dir: Option<&Path>, targets: &[String]) -> io::Result<Self> {
        let legs = match out_dir {
            Some(dir) => {
                fs::create_dir_all(dir)?;
                let mut writers = BTreeMap::new();
                for target in targets {
                    validate_leg_target_name(target)?;
                    let path = dir.join(format!("{target}.jsonl"));
                    let file = File::create(path)?;
                    writers.insert(target.clone(), BufWriter::new(file));
                }
                Some(writers)
            }
            None => None,
        };
        Ok(Self { combined, legs })
    }

    /// Write one case verdict line to the combined stream and matching target leg file.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if serialization or writing fails.
    pub(crate) fn write_case(&mut self, verdict: &CaseVerdict) -> io::Result<()> {
        let line = verdict.to_jsonl_line().map_err(json_io_err)?;
        write_line(&mut self.combined, &line)?;
        if let Some(legs) = &mut self.legs
            && let Some(writer) = legs.get_mut(&verdict.target)
        {
            write_line(writer, &line)?;
        }
        Ok(())
    }

    /// Write one target summary line to the combined stream and matching target leg file.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if serialization or writing fails.
    pub(crate) fn write_summary(&mut self, summary: &TargetSummary) -> io::Result<()> {
        let line = summary.to_jsonl_line().map_err(json_io_err)?;
        write_line(&mut self.combined, &line)?;
        if let Some(legs) = &mut self.legs
            && let Some(writer) = legs.get_mut(&summary.target)
        {
            write_line(writer, &line)?;
        }
        Ok(())
    }

    /// Flush all emitted case verdicts and summary rows from `buffer`.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if serialization or writing fails.
    pub(crate) fn write_all(
        &mut self,
        verdicts: &[CaseVerdict],
        summaries: &[TargetSummary],
    ) -> io::Result<()> {
        for verdict in verdicts {
            self.write_case(verdict)?;
        }
        for summary in summaries {
            self.write_summary(summary)?;
        }
        self.flush()
    }

    /// Flush the combined stream and every open leg writer.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if flushing fails.
    pub(crate) fn flush(&mut self) -> io::Result<()> {
        self.combined.flush()?;
        if let Some(legs) = &mut self.legs {
            for writer in legs.values_mut() {
                writer.flush()?;
            }
        }
        Ok(())
    }
}

fn validate_leg_target_name(target: &str) -> io::Result<()> {
    if target.is_empty()
        || target == "."
        || target == ".."
        || target.contains('/')
        || target.contains('\\')
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid leg target filename `{target}`"),
        ));
    }
    Ok(())
}

fn write_line<W: Write>(writer: &mut W, line: &str) -> io::Result<()> {
    writer.write_all(line.as_bytes())?;
    writer.write_all(b"\n")
}

fn json_io_err(error: serde_json::Error) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error)
}
