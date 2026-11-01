//! Safetensors header inspection for `faber model`, independent of the compiler pipeline.
//!
//! The command accepts a regular file with a case-insensitive `.safetensors` extension, reads the
//! whole file into memory, and prints header metadata and tensor summaries. Payload bytes are not
//! decoded or materialized as tensors; inference, tokenizers, and runtime/device admission live
//! elsewhere. Unsupported extensions, input I/O, and malformed headers have separate exit paths.
//!
//! The parser accepts bytes containing an eight-byte little-endian header length, that many bytes
//! of UTF-8 JSON (with optional space padding), and an uninterpreted payload. It checks JSON
//! field shapes, not full safetensors validity: dtype names, offset pairs, payload coverage, and
//! alignment are not validated. Length and element-count arithmetic is unchecked; see
//! `parse_safetensors_metadata` for panic conditions. Successful inspection is not permission to
//! load or execute the model. The wire specification is at
//! <https://huggingface.co/docs/safetensors/en/spec>.

use crate::cli::{ModelCommand, ModelInspectArgs};
use serde_json::Value;
use std::fmt;
use std::fs;

/// Display-only tensor declaration, with no owned or borrowed tensor payload.
///
/// Fields preserve header values rather than certifying a valid storage layout.
#[derive(Debug)]
struct TensorInfo {
    /// Header object key identifying the tensor; no name syntax is imposed here.
    name: String,
    /// Authored dtype string, not checked against a supported-dtype catalog.
    dtype: String,
    /// Unsigned dimensions in header order; empty means a scalar, with one element.
    shape: Vec<u64>,
    /// Authored payload-relative byte offsets; length, ordering, and bounds are not checked.
    data_offsets: Vec<u64>,
    /// Unchecked product of dimensions; empty gives one, and zero gives zero absent prior overflow.
    element_count: u64,
}

impl fmt::Display for TensorInfo {
    /// Format one human-readable row without interpreting dtype widths or dereferencing offsets.
    /// Formatter write failures propagate as `fmt::Error`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shape_str = self
            .shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let offset_str = self
            .data_offsets
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        write!(
            f,
            "  {:40} {:>8}  [{}]  offsets [{}]  {} elements",
            self.name, self.dtype, shape_str, offset_str, self.element_count
        )
    }
}

/// Header-only inspection result; an empty object is accepted and produces two empty vectors.
///
/// Both vectors follow `serde_json` object iteration order, not a promised file insertion order.
#[derive(Debug)]
struct SafetensorsHeader {
    /// Stringified `__metadata__` values; empty when that key is absent or is not an object.
    metadata: Vec<(String, String)>,
    /// Every root entry except `__metadata__`, parsed as a tensor declaration.
    tensors: Vec<TensorInfo>,
}

/// Dispatch a model subcommand; inspection owns stdout and reports failures through process exits.
/// No compiler session or execution engine is constructed.
pub(crate) fn cmd_model(command: ModelCommand) {
    match command {
        ModelCommand::Inspect(args) => cmd_model_inspect(args),
    }
}

/// Inspect a regular safetensors file and print its name, metadata, and numbered tensor rows.
///
/// Reads the complete file before parsing the header. Non-files and read failures exit with
/// `NO_INPUT`, unsupported extensions with `USAGE`, and parser errors with `DATA_ERROR`. This
/// handler does not catch parser arithmetic panics or write any model data back to disk.
fn cmd_model_inspect(args: ModelInspectArgs) {
    let path = &args.path;

    if !path.is_file() {
        match fs::metadata(path) {
            Err(err) => super::eprint_io_error(path, &err),
            Ok(_) => {
                eprintln!("error: no such file: {}", path.display());
                faber_cli::exit_status::exit_no_input();
            }
        }
    }
    if !path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
    {
        eprintln!(
            "error: unsupported file format: {} (expected .safetensors)",
            path.display()
        );
        faber_cli::exit_status::exit_usage();
    }

    let data = match fs::read(path) {
        Ok(d) => d,
        Err(e) => super::eprint_io_error(path, &e),
    };

    let header = match parse_safetensors_metadata(&data) {
        Ok(h) => h,
        Err(msg) => {
            eprintln!("error: invalid safetensors file: {}", msg);
            faber_cli::exit_status::exit_data_error();
        }
    };

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("<unknown>");

    println!("Model: {}", file_name);
    println!("Format: safetensors");
    println!("Tensors: {}", header.tensors.len());
    for (key, value) in &header.metadata {
        println!("  metadata  {}: {}", key, value);
    }
    println!();
    for (i, tensor) in header.tensors.iter().enumerate() {
        println!("  #{}  {}", i + 1, tensor);
    }
}

/// Parse the header prefix of `data`, leaving all payload bytes uninterpreted.
///
/// Accepts any string dtype, unsigned dimension vector, and unsigned offset vector, including an
/// empty offset vector. Unknown tensor fields are ignored. `__metadata__` is optional: a non-object
/// value is ignored, and object values of any JSON type are rendered to strings. The returned
/// declarations need not describe a valid tensor file, and no payload bytes need be present.
///
/// # Errors
///
/// Returns a message for a short length prefix, zero or truncated header, invalid UTF-8/JSON,
/// non-object root/tensor entry, missing required fields, or non-unsigned dimensions/offsets.
///
/// # Panics
///
/// Header-end addition and dimension multiplication can panic when overflow checks are enabled.
/// A wrapped header end can also make slicing panic even with overflow checks disabled. The length
/// is cast to `usize` without a checked conversion. Callers cannot rely on malformed lengths or
/// oversized shapes being reported as `Err`; arithmetic and payload validity are not verified here.
fn parse_safetensors_metadata(data: &[u8]) -> Result<SafetensorsHeader, String> {
    if data.len() < 8 {
        return Err(format!(
            "file too short: {} bytes, need at least 8 for header length",
            data.len()
        ));
    }

    // The prefix is the on-disk byte count, not a JSON character count; UTF-8 decoding must wait
    // until the header byte range has been selected.
    let mut header_len_bytes = [0_u8; 8];
    header_len_bytes.copy_from_slice(&data[..8]);
    let header_len = u64::from_le_bytes(header_len_bytes) as usize;
    if header_len == 0 {
        return Err("header length is zero".into());
    }
    let header_end = 8 + header_len;
    if data.len() < header_end {
        return Err(format!(
            "file too short: {} bytes, header claims {} bytes",
            data.len(),
            header_end
        ));
    }

    // Space padding belongs to the header length but not to the metadata text. No alignment or
    // payload-size check is made by this inspection-only reader.
    let header_bytes = &data[8..header_end];
    let header_str =
        std::str::from_utf8(header_bytes).map_err(|_| "header is not valid UTF-8".to_string())?;
    let header_str = header_str.trim_end_matches('\x20');

    let json: Value =
        serde_json::from_str(header_str).map_err(|e| format!("invalid JSON header: {}", e))?;

    let obj = json
        .as_object()
        .ok_or("header JSON root is not an object")?;

    // Metadata is displayed, not consumed as a typed model configuration. Preserve non-string
    // JSON values as text instead of requiring the safetensors string-only metadata convention.
    let mut metadata: Vec<(String, String)> = Vec::new();
    if let Some(meta_val) = obj.get("__metadata__")
        && let Some(meta_obj) = meta_val.as_object()
    {
        for (k, v) in meta_obj {
            let value_str = match v {
                Value::String(s) => s.clone(),
                Value::Number(n) => n.to_string(),
                Value::Bool(b) => b.to_string(),
                _ => v.to_string(),
            };
            metadata.push((k.clone(), value_str));
        }
    }

    // The reserved metadata object must not be interpreted as a tensor; all other root keys must
    // supply tensor-shaped fields even though payload/layout validation is outside this reader.
    let mut tensors: Vec<TensorInfo> = Vec::new();
    for (name, value) in obj {
        if name == "__metadata__" {
            continue;
        }
        let tensor_obj = value
            .as_object()
            .ok_or_else(|| format!("tensor entry '{}' is not a JSON object", name))?;

        let dtype = tensor_obj
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("tensor '{}' missing or invalid 'dtype'", name))?
            .to_string();

        let shape: Vec<u64> = tensor_obj
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("tensor '{}' missing or invalid 'shape'", name))?
            .iter()
            .map(|v| {
                v.as_u64()
                    .ok_or_else(|| format!("tensor '{}' shape contains non-u64 value", name))
            })
            .collect::<Result<Vec<_>, String>>()?;

        let data_offsets: Vec<u64> = tensor_obj
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("tensor '{}' missing or invalid 'data_offsets'", name))?
            .iter()
            .map(|v| {
                v.as_u64()
                    .ok_or_else(|| format!("tensor '{}' data_offsets contains non-u64 value", name))
            })
            .collect::<Result<Vec<_>, String>>()?;

        let element_count: u64 = shape.iter().product();

        tensors.push(TensorInfo {
            name: name.clone(),
            dtype,
            shape,
            data_offsets,
            element_count,
        });
    }

    Ok(SafetensorsHeader { metadata, tensors })
}

#[cfg(test)]
#[path = "model_test.rs"]
mod tests;
