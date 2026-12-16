//! Kernel signatures from an AMDGPU code object (HSACO).
//!
//! HIP cannot be asked a kernel's parameter sizes (CUDA has
//! `cuFuncGetParamInfo`; HIP has no equivalent), but the code object carries
//! them: an `NT_AMDGPU_METADATA` note, owner `AMDGPU`, holds a `MessagePack` map
//! whose `amdhsa.kernels` array describes every kernel and its arguments. HIP
//! itself reads the same note to lay out a launch, so reading it here gives
//! the driver the real signature it must check a launch against.
//!
//! Only what the driver needs is decoded: the kernel names, the explicit
//! arguments' sizes in kernel-argument order, and the code object's target.
//! The compiler-generated hidden arguments (`hidden_block_count_x`,
//! `hidden_global_offset_x`, `hidden_hostcall_buffer`, ...) are not part of a
//! signature: `hipModuleLaunchKernel` fills them, and a launch supplies only
//! the explicit ones through `kernelParams`.
//!
//! The input is untrusted bytes, so every read is bounds-checked, nesting is
//! limited, and a malformed image is a [`AmdErrorClass::Rejected`] failure,
//! never a panic.

use std::collections::BTreeMap;

use crate::driver::{AmdError, AmdErrorClass, AmdResult, EntrySignature};

/// `NT_AMDGPU_METADATA`: the note type of the code object v3+ metadata.
const NT_AMDGPU_METADATA: u32 = 32;
/// `EM_AMDGPU`.
const EM_AMDGPU: u16 = 224;
/// `PT_NOTE`.
const PT_NOTE: u32 = 4;
/// The magic of a `clang-offload-bundler` bundle, which is not a code object.
const BUNDLE_MAGIC: &[u8] = b"__CLANG_OFFLOAD_BUNDLE__";
/// Deepest `MessagePack` nesting accepted; real metadata nests four levels.
const MAX_DEPTH: usize = 16;

/// What the driver needs from a code object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodeObject {
    /// `amdhsa.target`, for example `amdgcn-amd-amdhsa-unknown-gfx942` or
    /// `amdgcn-amd-amdhsa--gfx942:xnack+`, when present. When it is absent the
    /// ELF header's machine field names the processor.
    pub target: Option<String>,
    /// `EF_AMDGPU_MACH`, the low byte of the ELF `e_flags`.
    pub mach: u32,
    /// Every kernel and its explicit-argument sizes.
    pub kernels: BTreeMap<String, EntrySignature>,
    /// Explicit argument indices whose metadata declares a global pointer.
    pub global_buffers: BTreeMap<String, Vec<usize>>,
}

impl CodeObject {
    /// The `gfx` processor the code object was built for, without feature
    /// flags (`gfx942`), or `None` when it is unknown or a generic target
    /// (`gfx9-generic`) that several processors accept. The metadata target
    /// wins; otherwise the ELF machine field is looked up in
    /// [`processor_for_mach`].
    #[must_use]
    pub fn processor(&self) -> Option<&str> {
        if let Some(target) = self.target.as_deref() {
            // `<arch>-<vendor>-<os>-<env>-<gfx>[:features]`: the processor is
            // the last dash-separated field once the features are cut off.
            let processor = target.split(':').next()?.rsplit('-').next()?;
            return (processor.starts_with("gfx") && !processor.contains("generic"))
                .then_some(processor);
        }
        processor_for_mach(self.mach)
    }
}

/// The processor an `EF_AMDGPU_MACH` value names, for the targets whose
/// values are pinned here. Every entry was read back from the ELF header of an
/// object `llc -mcpu=<processor>` produced; a value not listed (generic
/// targets, newer processors) is unknown rather than guessed, and an unknown
/// processor is never a reason to refuse a code object.
#[must_use]
pub fn processor_for_mach(mach: u32) -> Option<&'static str> {
    Some(match mach {
        0x2c => "gfx900",
        0x2f => "gfx906",
        0x30 => "gfx908",
        0x33 => "gfx1010",
        0x36 => "gfx1030",
        0x37 => "gfx1031",
        0x3f => "gfx90a",
        0x41 => "gfx1100",
        0x43 => "gfx1150",
        0x44 => "gfx1103",
        0x46 => "gfx1101",
        0x47 => "gfx1102",
        0x48 => "gfx1200",
        0x4a => "gfx1151",
        0x4c => "gfx942",
        0x4e => "gfx1201",
        0x4f => "gfx950",
        _ => return None,
    })
}

fn reject(message: impl Into<String>) -> AmdError {
    AmdError::new(AmdErrorClass::Rejected, message)
}

/// Whether `image` starts with the ELF magic, the shape of a real code object.
#[must_use]
pub fn is_elf(image: &[u8]) -> bool {
    image.starts_with(b"\x7fELF")
}

/// Decode the kernels and target of an AMDGPU code object.
///
/// # Errors
///
/// [`AmdErrorClass::Rejected`] when the image is not a 64-bit little-endian
/// AMDGPU ELF, has no `NT_AMDGPU_METADATA` note, or the note is malformed;
/// [`AmdErrorClass::UnsupportedNotYet`] for a clang offload bundle, which is a
/// container of code objects and not itself one.
pub fn parse(image: &[u8]) -> AmdResult<CodeObject> {
    if image.starts_with(BUNDLE_MAGIC) {
        return Err(AmdError::not_yet(
            "the image is a clang offload bundle; supply the device code object itself",
        ));
    }
    let notes = note_segments(image)?;
    // `e_flags` is at offset 48 of the ELF64 header; the low byte is the
    // machine. `note_segments` has already proven the header is long enough.
    let mach = u32_at(image, 48)? & 0xff;
    for segment in notes {
        if let Some(descriptor) = find_metadata(segment)? {
            return decode_metadata(descriptor, mach);
        }
    }
    Err(
        reject("the code object has no AMDGPU metadata note (code object v3 or newer is required)")
            .with_arg("missing_note", "NT_AMDGPU_METADATA"),
    )
}

/// Refuse a code object built for a different processor than the device.
///
/// A code object is machine code for one `gfx` processor (or a generic
/// target a family accepts); there is no JIT, so a mismatch can never run.
/// The check names both processors, which the runtime's own load error does
/// not. A code object with no target, or a generic one, is left to the
/// runtime; so is a device whose architecture is unknown.
///
/// # Errors
///
/// [`AmdErrorClass::Rejected`] when both processors are known and differ.
pub fn check_target(object: &CodeObject, device_arch: Option<&str>) -> AmdResult<()> {
    let (Some(built_for), Some(device)) = (
        object.processor(),
        device_arch.and_then(crate::driver::gfx_target),
    ) else {
        return Ok(());
    };
    if built_for == device.processor {
        return Ok(());
    }
    Err(reject(format!(
        "the code object is built for {built_for}, the device is {}",
        device.processor
    ))
    .with_arg("code_object_processor", built_for)
    .with_arg("device_processor", device.processor))
}

struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> AmdResult<&'a [u8]> {
        if self.bytes.len() < len {
            return Err(reject("the metadata is truncated"));
        }
        let (head, tail) = self.bytes.split_at(len);
        self.bytes = tail;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> AmdResult<[u8; N]> {
        let mut out = [0_u8; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }
}

fn u16_at(bytes: &[u8], at: usize) -> AmdResult<u16> {
    let end = at
        .checked_add(2)
        .ok_or_else(|| reject("ELF offset overflows"))?;
    let slice = bytes
        .get(at..end)
        .ok_or_else(|| reject("the ELF header is truncated"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn u32_at(bytes: &[u8], at: usize) -> AmdResult<u32> {
    let end = at
        .checked_add(4)
        .ok_or_else(|| reject("ELF offset overflows"))?;
    let slice = bytes
        .get(at..end)
        .ok_or_else(|| reject("the ELF header is truncated"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn u64_at(bytes: &[u8], at: usize) -> AmdResult<u64> {
    let end = at
        .checked_add(8)
        .ok_or_else(|| reject("ELF offset overflows"))?;
    let slice = bytes
        .get(at..end)
        .ok_or_else(|| reject("the ELF header is truncated"))?;
    let mut raw = [0_u8; 8];
    raw.copy_from_slice(slice);
    Ok(u64::from_le_bytes(raw))
}

fn to_usize(value: u64) -> AmdResult<usize> {
    usize::try_from(value).map_err(|_| reject("ELF offset exceeds the address space"))
}

/// The bytes of every `PT_NOTE` segment.
fn note_segments(image: &[u8]) -> AmdResult<Vec<&[u8]>> {
    if !is_elf(image) {
        return Err(reject("the image is not an ELF code object"));
    }
    // e_ident: class 2 = ELFCLASS64, data 1 = ELFDATA2LSB.
    if image.get(4) != Some(&2) || image.get(5) != Some(&1) {
        return Err(reject("the code object is not a 64-bit little-endian ELF"));
    }
    let machine = u16_at(image, 18)?;
    if machine != EM_AMDGPU {
        return Err(reject("the ELF image is not an AMDGPU code object")
            .with_arg("elf_machine", machine.to_string())
            .with_arg("expected_elf_machine", EM_AMDGPU.to_string()));
    }
    let phoff = to_usize(u64_at(image, 32)?)?;
    let phentsize = usize::from(u16_at(image, 54)?);
    let phnum = usize::from(u16_at(image, 56)?);
    // Elf64_Phdr is 56 bytes; a smaller entry size cannot hold its fields.
    if phnum != 0 && phentsize < 56 {
        return Err(reject("the program header entries are too small"));
    }
    let mut segments = Vec::new();
    for index in 0..phnum {
        let entry = index
            .checked_mul(phentsize)
            .and_then(|delta| phoff.checked_add(delta))
            .ok_or_else(|| reject("program header offset overflows"))?;
        if u32_at(image, entry)? != PT_NOTE {
            continue;
        }
        let offset = to_usize(u64_at(image, entry + 8)?)?;
        let size = to_usize(u64_at(image, entry + 32)?)?;
        let end = offset
            .checked_add(size)
            .ok_or_else(|| reject("note segment range overflows"))?;
        let segment = image
            .get(offset..end)
            .ok_or_else(|| reject("a note segment lies outside the image"))?;
        segments.push(segment);
    }
    Ok(segments)
}

/// The descriptor of the `AMDGPU` `NT_AMDGPU_METADATA` note in one segment.
fn find_metadata(segment: &[u8]) -> AmdResult<Option<&[u8]>> {
    let mut reader = Reader { bytes: segment };
    while !reader.bytes.is_empty() {
        let namesz = to_usize(u64::from(u32::from_le_bytes(reader.array()?)))?;
        let descsz = to_usize(u64::from(u32::from_le_bytes(reader.array()?)))?;
        let kind = u32::from_le_bytes(reader.array()?);
        let name = reader.take(pad4(namesz)?)?;
        let desc = reader.take(pad4(descsz)?)?;
        let owner = name
            .get(..namesz)
            .ok_or_else(|| reject("note name overruns its field"))?;
        if kind == NT_AMDGPU_METADATA && owner.strip_suffix(&[0]).unwrap_or(owner) == b"AMDGPU" {
            return desc
                .get(..descsz)
                .map(Some)
                .ok_or_else(|| reject("note descriptor overruns its field"));
        }
    }
    Ok(None)
}

fn pad4(len: usize) -> AmdResult<usize> {
    len.checked_add(3)
        .map(|padded| padded & !3)
        .ok_or_else(|| reject("note field size overflows"))
}

/// A decoded `MessagePack` value; only the shapes the metadata uses.
#[derive(Debug)]
enum Value {
    Nil,
    Bool,
    Int(i128),
    Float,
    Str(String),
    Bin,
    Array(Vec<Value>),
    Map(Vec<(Value, Value)>),
}

impl Value {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(text) => Some(text),
            _ => None,
        }
    }

    fn as_u32(&self) -> Option<u32> {
        match self {
            Self::Int(value) => u32::try_from(*value).ok(),
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Map(entries) => entries
                .iter()
                .find(|(name, _)| name.as_str() == Some(key))
                .map(|(_, value)| value),
            _ => None,
        }
    }
}

fn read_value(reader: &mut Reader<'_>, depth: usize) -> AmdResult<Value> {
    if depth > MAX_DEPTH {
        return Err(reject("the metadata nests too deeply"));
    }
    let [tag] = reader.array()?;
    let be = |reader: &mut Reader<'_>, width: usize| -> AmdResult<u64> {
        let bytes = reader.take(width)?;
        Ok(bytes
            .iter()
            .fold(0_u64, |acc, byte| (acc << 8) | u64::from(*byte)))
    };
    let len = |reader: &mut Reader<'_>, width: usize| -> AmdResult<usize> {
        to_usize(be(reader, width)?)
    };
    match tag {
        0x00..=0x7f => Ok(Value::Int(i128::from(tag))),
        0x80..=0x8f => read_map(reader, usize::from(tag & 0x0f), depth),
        0x90..=0x9f => read_array(reader, usize::from(tag & 0x0f), depth),
        0xa0..=0xbf => read_str(reader, usize::from(tag & 0x1f)),
        0xc0 => Ok(Value::Nil),
        0xc2 | 0xc3 => Ok(Value::Bool),
        0xc4 => {
            let n = len(reader, 1)?;
            reader.take(n)?;
            Ok(Value::Bin)
        }
        0xc5 => {
            let n = len(reader, 2)?;
            reader.take(n)?;
            Ok(Value::Bin)
        }
        0xc6 => {
            let n = len(reader, 4)?;
            reader.take(n)?;
            Ok(Value::Bin)
        }
        0xca => {
            reader.take(4)?;
            Ok(Value::Float)
        }
        0xcb => {
            reader.take(8)?;
            Ok(Value::Float)
        }
        0xcc => Ok(Value::Int(i128::from(be(reader, 1)?))),
        0xcd => Ok(Value::Int(i128::from(be(reader, 2)?))),
        0xce => Ok(Value::Int(i128::from(be(reader, 4)?))),
        0xcf => Ok(Value::Int(i128::from(be(reader, 8)?))),
        0xd0 => Ok(Value::Int(i128::from(i8::from_be_bytes(reader.array()?)))),
        0xd1 => Ok(Value::Int(i128::from(i16::from_be_bytes(reader.array()?)))),
        0xd2 => Ok(Value::Int(i128::from(i32::from_be_bytes(reader.array()?)))),
        0xd3 => Ok(Value::Int(i128::from(i64::from_be_bytes(reader.array()?)))),
        0xd9 => {
            let n = len(reader, 1)?;
            read_str(reader, n)
        }
        0xda => {
            let n = len(reader, 2)?;
            read_str(reader, n)
        }
        0xdb => {
            let n = len(reader, 4)?;
            read_str(reader, n)
        }
        0xdc => {
            let n = len(reader, 2)?;
            read_array(reader, n, depth)
        }
        0xdd => {
            let n = len(reader, 4)?;
            read_array(reader, n, depth)
        }
        0xde => {
            let n = len(reader, 2)?;
            read_map(reader, n, depth)
        }
        0xdf => {
            let n = len(reader, 4)?;
            read_map(reader, n, depth)
        }
        0xe0..=0xff => Ok(Value::Int(i128::from(i8::from_be_bytes([tag])))),
        // 0xc1 is never used; ext types (0xc7..=0xc9, 0xd4..=0xd8) do not occur.
        other => Err(reject(format!(
            "the metadata uses MessagePack tag {other:#04x}, which AMDGPU metadata never does"
        ))),
    }
}

fn read_str(reader: &mut Reader<'_>, len: usize) -> AmdResult<Value> {
    let bytes = reader.take(len)?;
    String::from_utf8(bytes.to_vec())
        .map(Value::Str)
        .map_err(|_| reject("the metadata holds a string that is not UTF-8"))
}

fn read_array(reader: &mut Reader<'_>, len: usize, depth: usize) -> AmdResult<Value> {
    // Every element is at least one byte, so a count past the remaining bytes
    // is malformed; this also bounds the allocation below.
    if len > reader.bytes.len() {
        return Err(reject("the metadata array is longer than the note"));
    }
    let mut items = Vec::with_capacity(len);
    for _ in 0..len {
        items.push(read_value(reader, depth + 1)?);
    }
    Ok(Value::Array(items))
}

fn read_map(reader: &mut Reader<'_>, len: usize, depth: usize) -> AmdResult<Value> {
    if len > reader.bytes.len() / 2 {
        return Err(reject("the metadata map is longer than the note"));
    }
    let mut entries = Vec::with_capacity(len);
    for _ in 0..len {
        let key = read_value(reader, depth + 1)?;
        let value = read_value(reader, depth + 1)?;
        entries.push((key, value));
    }
    Ok(Value::Map(entries))
}

fn decode_metadata(descriptor: &[u8], mach: u32) -> AmdResult<CodeObject> {
    let mut reader = Reader { bytes: descriptor };
    let root = read_value(&mut reader, 0)?;
    let Some(Value::Array(kernels)) = root.get("amdhsa.kernels") else {
        return Err(reject("the metadata has no `amdhsa.kernels` array"));
    };
    let target = root
        .get("amdhsa.target")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let mut signatures = BTreeMap::new();
    let mut global_buffers = BTreeMap::new();
    for kernel in kernels {
        let name = kernel
            .get(".name")
            .and_then(Value::as_str)
            .ok_or_else(|| reject("a kernel in the metadata has no `.name`"))?;
        let mut explicit: Vec<(u32, u32, bool)> = Vec::new();
        match kernel.get(".args") {
            None | Some(Value::Nil) => {}
            Some(Value::Array(arguments)) => {
                for argument in arguments {
                    let kind = argument
                        .get(".value_kind")
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            reject(format!(
                                "kernel `{name}` has an argument with no `.value_kind`"
                            ))
                        })?;
                    if kind.starts_with("hidden_") {
                        continue;
                    }
                    let size = argument
                        .get(".size")
                        .and_then(Value::as_u32)
                        .ok_or_else(|| {
                            reject(format!("kernel `{name}` has an argument with no `.size`"))
                                .with_arg("kernel", name)
                                .with_arg("missing_field", ".size")
                        })?;
                    let offset =
                        argument
                            .get(".offset")
                            .and_then(Value::as_u32)
                            .ok_or_else(|| {
                                reject(format!("kernel `{name}` has an argument with no `.offset`"))
                            })?;
                    explicit.push((offset, size, kind == "global_buffer"));
                }
            }
            Some(_) => return Err(reject(format!("kernel `{name}` has a malformed `.args`"))),
        }
        explicit.sort_unstable();
        global_buffers.insert(
            name.to_owned(),
            explicit
                .iter()
                .enumerate()
                .filter_map(|(i, (_, _, pointer))| pointer.then_some(i))
                .collect(),
        );
        signatures.insert(
            name.to_owned(),
            EntrySignature {
                param_sizes: explicit.into_iter().map(|(_, size, _)| size).collect(),
            },
        );
    }
    Ok(CodeObject {
        target,
        mach,
        kernels: signatures,
        global_buffers,
    })
}

#[cfg(test)]
#[path = "codeobject_test.rs"]
pub(crate) mod tests;
