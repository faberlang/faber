//! CLIF JIT vs LIR oracle parity for the scalar operator slice.

use super::*;
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir_oracle::{NoopHost, Outcome, run};
use radix_mir::{
    MirBlock, MirCallee, MirInterner, MirLocal, MirParam, MirParamMode, MirProgram, MirStatement,
    MirSwitchCase, MirTerminator, MirValidationContext,
};

pub(crate) mod clif_jit {
    use std::cell::Cell;
    use std::ffi::c_void;
    use std::io::Write;
    use std::process::Command;
    use std::sync::Mutex;

    use radix_lexer::Interner;
    use radix_lir::semantics::Scalar;
    use radix_mir::{MirFunctionId, ValidatedMir};
    use radix_mir_clif::abi;
    use radix_runtime_contract::clif_shapes::{
        FaberClifListCell, FaberClifListHeader, FaberClifRecordField, FaberClifRecordHeader,
    };
    use radix_runtime_contract::display::{display_bivalens, display_fractus};
    use radix_runtime_contract::display_tokens::DisplayTokens;

    const TRAP_CHILD_EXIT: i32 = 87;
    const CHILD_CASE_ENV: &str = "RADIX_LIR_LOWER_TRAP_CASE";

    thread_local! {
        static TRAP_ORDINAL: Cell<usize> = const { Cell::new(0) };
        static WIDE_HI_SLOT: Cell<i64> = const { Cell::new(0) };
        static PARSE_STATUS_SLOT: Cell<i32> = const { Cell::new(0) };
    }

    pub(crate) fn in_trap_child() -> bool {
        std::env::var(CHILD_CASE_ENV).is_ok()
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub(crate) enum ClifValue {
        Int(i64),
        Float(f64),
        Bool(bool),
        Bits(u64),
        Nil,
        Other(i64, i64),
    }

    pub(crate) fn values_match(value: ClifValue, scalar: &Scalar) -> bool {
        match (value, scalar) {
            (ClifValue::Int(n), Scalar::I64(b)) => n == *b,
            (ClifValue::Int(n), Scalar::I32(b)) => {
                n == i64::from(*b) || n == i64::from((*b).cast_unsigned())
            }
            (ClifValue::Int(n), Scalar::I16(b)) => {
                n == i64::from(*b) || n == i64::from((*b).cast_unsigned())
            }
            (ClifValue::Int(n), Scalar::I8(b)) => {
                n == i64::from(*b) || n == i64::from((*b).cast_unsigned())
            }
            (ClifValue::Bits(n), Scalar::I64(b)) => n == (*b).cast_unsigned(),
            (ClifValue::Bits(n), Scalar::I32(b)) => n == u64::from((*b).cast_unsigned()),
            (ClifValue::Bits(n), Scalar::I16(b)) => n == u64::from((*b).cast_unsigned()),
            (ClifValue::Bits(n), Scalar::I8(b)) => n == u64::from((*b).cast_unsigned()),
            (ClifValue::Float(n), Scalar::F64(b)) => n.to_bits() == b.to_bits(),
            (ClifValue::Float(n), Scalar::F32(b)) => (n as f32).to_bits() == b.to_bits(),
            (ClifValue::Bool(n), Scalar::I8(b)) => i8::from(n) == *b,
            _ => false,
        }
    }

    #[repr(C)]
    struct JitOptCell {
        tag: i32,
        bits: i64,
    }

    #[repr(C)]
    struct JitRecord {
        header: FaberClifRecordHeader,
        backing: Vec<FaberClifRecordField>,
        name: String,
        variant: bool,
    }

    impl JitRecord {
        fn new_boxed(name: String, variant: bool) -> Box<Self> {
            let mut rec = Box::new(Self {
                header: FaberClifRecordHeader {
                    fields: std::ptr::null_mut(),
                    len: 0,
                    capacity: 0,
                },
                backing: Vec::new(),
                name,
                variant,
            });
            rec.sync();
            rec
        }

        fn sync(&mut self) {
            self.header.fields = self.backing.as_mut_ptr();
            self.header.len = self.backing.len();
            self.header.capacity = self.backing.capacity();
        }
    }

    #[repr(C)]
    struct JitList {
        header: FaberClifListHeader,
        backing: Vec<FaberClifListCell>,
    }

    impl JitList {
        fn new_boxed() -> Box<Self> {
            let mut list = Box::new(Self {
                header: FaberClifListHeader {
                    items: std::ptr::null_mut(),
                    len: 0,
                    capacity: 0,
                    wide_storage: std::ptr::null_mut(),
                    wide_len: 0,
                    wide_capacity: 0,
                },
                backing: Vec::new(),
            });
            list.sync();
            list
        }

        fn sync(&mut self) {
            self.header.items = self.backing.as_mut_ptr();
            self.header.len = self.backing.len();
            self.header.capacity = self.backing.capacity();
        }
    }

    struct HostInner {
        tokens: DisplayTokens,
        stdout_lines: Vec<String>,
        stderr_lines: Vec<String>,
        texts: Vec<Box<[u64]>>,
        opts: Vec<Box<JitOptCell>>,
        records: Vec<Box<JitRecord>>,
        lists: Vec<Box<JitList>>,
        trap_exit_code: Option<i32>,
    }

    impl Default for HostInner {
        fn default() -> Self {
            Self {
                tokens: DisplayTokens::latin(),
                stdout_lines: Vec::new(),
                stderr_lines: Vec::new(),
                texts: Vec::new(),
                opts: Vec::new(),
                records: Vec::new(),
                lists: Vec::new(),
                trap_exit_code: None,
            }
        }
    }

    impl HostInner {
        fn alloc_text(&mut self, bytes: &[u8]) -> *const u8 {
            let mut storage = vec![0u64; (8 + bytes.len()).div_ceil(8)].into_boxed_slice();
            let ptr = storage.as_mut_ptr().cast::<u8>();
            // SAFETY: storage holds the i64 byte length header followed by payload bytes.
            unsafe {
                ptr.cast::<i64>().write(i64::try_from(bytes.len()).unwrap());
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(8), bytes.len());
            }
            self.texts.push(storage);
            ptr
        }

        fn alloc_opt(&mut self, tag: i32, bits: i64) -> *mut c_void {
            let mut cell = Box::new(JitOptCell { tag, bits });
            let ptr: *mut JitOptCell = &raw mut *cell;
            self.opts.push(cell);
            ptr.cast()
        }

        fn push_line(&mut self, stream: i32, line: String) {
            if stream == 1 {
                self.stderr_lines.push(line);
            } else {
                self.stdout_lines.push(line);
            }
        }
    }

    struct JitHost {
        inner: Mutex<HostInner>,
    }

    impl JitHost {
        fn new(trap_exit_code: Option<i32>) -> Self {
            let mut inner = HostInner::default();
            inner.trap_exit_code = trap_exit_code;
            Self {
                inner: Mutex::new(inner),
            }
        }
    }

    unsafe fn read_clif_text(ptr: *const u8) -> String {
        assert!(!ptr.is_null(), "null CLIF text handle");
        // SAFETY: CLIF text handles store an i64 byte length followed by UTF-8 bytes.
        let len = usize::try_from(unsafe { *ptr.cast::<i64>() }).expect("non-negative text len");
        let bytes = unsafe { std::slice::from_raw_parts(ptr.add(8), len) };
        String::from_utf8(bytes.to_vec()).expect("valid UTF-8 CLIF text")
    }

    unsafe fn read_raw_utf8(ptr: *const u8, len: i64) -> String {
        let count = usize::try_from(len).unwrap_or(0);
        if count == 0 || ptr.is_null() {
            return String::new();
        }
        // SAFETY: caller supplies a valid byte slice of `len` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(ptr, count) };
        String::from_utf8_lossy(bytes).into_owned()
    }

    unsafe fn handle_trap(host: *mut JitHost, message: &str) -> ! {
        // SAFETY: JIT passes a live `&mut JitHost`.
        let inner = unsafe { &*host }.inner.lock().unwrap();
        if let Some(code) = inner.trap_exit_code {
            let mut out = std::io::stdout().lock();
            let _ = writeln!(out, "trap={message}");
            let _ = out.flush();
            std::process::exit(code);
        }
        panic!("unexpected CLIF JIT trap: {message}");
    }

    unsafe extern "C" fn set_display_tokens(
        host: *mut JitHost,
        t_ptr: *const u8,
        t_len: i64,
        f_ptr: *const u8,
        f_len: i64,
        n_ptr: *const u8,
        n_len: i64,
        u_ptr: *const u8,
        u_len: i64,
    ) {
        let mut inner = unsafe { &*host }.inner.lock().unwrap();
        inner.tokens = DisplayTokens {
            true_: unsafe { read_raw_utf8(t_ptr, t_len) },
            false_: unsafe { read_raw_utf8(f_ptr, f_len) },
            none: unsafe { read_raw_utf8(n_ptr, n_len) },
            tuple: unsafe { read_raw_utf8(u_ptr, u_len) },
        };
    }

    extern "C" fn call_boundary(_: *mut JitHost) {}

    unsafe extern "C" fn console_open(_: *mut JitHost, ptr: *const u8, len: i64) -> i64 {
        match unsafe { read_raw_utf8(ptr, len) }.as_str() {
            "consolum:dic" => 1,
            "consolum:mone" => 2,
            _ => panic!("unexpected route"),
        }
    }
    unsafe extern "C" fn console_send(host: *mut JitHost, handle: i64, tag: i32, bits: i64) -> i8 {
        assert_eq!(i64::from(tag), abi::TAG_TEXT);
        let text = unsafe { read_clif_text(bits as *const u8) };
        unsafe { &*host }
            .inner
            .lock()
            .unwrap()
            .push_line((handle - 1) as i32, text);
        1
    }

    unsafe extern "C" fn text_from_i64(host: *mut JitHost, value: i64) -> *const u8 {
        let text = value.to_string();
        unsafe { &*host }
            .inner
            .lock()
            .unwrap()
            .alloc_text(text.as_bytes())
    }

    unsafe extern "C" fn text_from_f64(host: *mut JitHost, value: f64, narrow: i32) -> *const u8 {
        let text = if narrow != 0 {
            display_fractus(f64::from(value as f32))
        } else {
            display_fractus(value)
        };
        unsafe { &*host }
            .inner
            .lock()
            .unwrap()
            .alloc_text(text.as_bytes())
    }

    unsafe extern "C" fn text_from_bool(host: *mut JitHost, value: i8) -> *const u8 {
        let mut inner = unsafe { &*host }.inner.lock().unwrap();
        let text = display_bivalens(value != 0, &inner.tokens).to_owned();
        inner.alloc_text(text.as_bytes())
    }

    unsafe extern "C" fn text_from_wide(host: *mut JitHost, low: i64, high: i64) -> *const u8 {
        let val = (i128::from(high) << 64) | i128::from(low.cast_unsigned());
        let text = val.to_string();
        unsafe { &*host }
            .inner
            .lock()
            .unwrap()
            .alloc_text(text.as_bytes())
    }

    unsafe extern "C" fn text_concat(host: *mut JitHost, a: *const u8, b: *const u8) -> *const u8 {
        let mut combined = unsafe { read_clif_text(a) };
        combined.push_str(&unsafe { read_clif_text(b) });
        unsafe { &*host }
            .inner
            .lock()
            .unwrap()
            .alloc_text(combined.as_bytes())
    }

    unsafe extern "C" fn text_eq(_: *mut JitHost, a: *const u8, b: *const u8) -> i8 {
        i8::from(unsafe { read_clif_text(a) } == unsafe { read_clif_text(b) })
    }

    unsafe extern "C" fn opt_some(host: *mut JitHost, tag: i32, bits: i64) -> *mut c_void {
        unsafe { &*host }.inner.lock().unwrap().alloc_opt(tag, bits)
    }

    unsafe extern "C" fn opt_bits(host: *mut JitHost, opt: *const c_void) -> i64 {
        if opt.is_null() {
            unsafe { handle_trap(host, "cannot unwrap nil optional") };
        }
        unsafe { (*opt.cast::<JitOptCell>()).bits }
    }

    unsafe extern "C" fn opt_bits_or(_: *mut JitHost, opt: *const c_void, fallback: i64) -> i64 {
        if opt.is_null() {
            fallback
        } else {
            unsafe { (*opt.cast::<JitOptCell>()).bits }
        }
    }

    unsafe extern "C" fn union_has_tag(_: *mut JitHost, opt: *const c_void, tag: i32) -> i8 {
        if opt.is_null() {
            return 0;
        }
        i8::from(unsafe { (*opt.cast::<JitOptCell>()).tag } == tag)
    }

    unsafe extern "C" fn record_new(
        host: *mut JitHost,
        name: *const u8,
        variant: i32,
    ) -> *mut c_void {
        let label = if name.is_null() {
            String::new()
        } else {
            unsafe { read_clif_text(name) }
        };
        let mut rec = JitRecord::new_boxed(label, variant != 0);
        let ptr: *mut JitRecord = &raw mut *rec;
        unsafe { &*host }.inner.lock().unwrap().records.push(rec);
        ptr.cast()
    }

    unsafe extern "C" fn record_new_wide(
        host: *mut JitHost,
        name: *const u8,
        variant: i32,
        _field_capacity: i64,
        _wide_words: i64,
    ) -> *mut c_void {
        unsafe { record_new(host, name, variant) }
    }

    unsafe extern "C" fn record_set(
        _: *mut JitHost,
        record: *mut c_void,
        index: i64,
        field_name: *const u8,
        tag: i32,
        bits: i64,
    ) {
        let rec = unsafe { &mut *record.cast::<JitRecord>() };
        let idx = usize::try_from(index).expect("non-negative record field index");
        if rec.backing.len() <= idx {
            rec.backing.resize(
                idx + 1,
                FaberClifRecordField {
                    name: field_name,
                    tag: 0,
                    initialized: 0,
                    bits: 0,
                },
            );
        }
        rec.backing[idx] = FaberClifRecordField {
            name: field_name,
            tag,
            initialized: 1,
            bits,
        };
        rec.sync();
    }

    unsafe extern "C" fn record_get(_: *mut JitHost, record: *const c_void, index: i64) -> i64 {
        let rec = unsafe { &*record.cast::<JitRecord>() };
        let Ok(idx) = usize::try_from(index) else {
            return 0;
        };
        rec.backing.get(idx).map_or(0, |f| f.bits)
    }

    unsafe extern "C" fn record_is_named(
        _: *mut JitHost,
        record: *const c_void,
        expected: *const u8,
        variant: i32,
    ) -> i8 {
        if record.is_null() {
            return 0;
        }
        let rec = unsafe { &*record.cast::<JitRecord>() };
        let want = unsafe { read_clif_text(expected) };
        i8::from(
            rec.variant == (variant != 0)
                && (rec.name == want || rec.name.starts_with(&format!("{want}."))),
        )
    }

    unsafe extern "C" fn union_is_struct(
        host: *mut JitHost,
        opt: *const c_void,
        expected: *const u8,
    ) -> i8 {
        if opt.is_null() {
            return 0;
        }
        let cell = unsafe { &*opt.cast::<JitOptCell>() };
        if i64::from(cell.tag) != abi::TAG_STRUCT {
            return 0;
        }
        unsafe { record_is_named(host, cell.bits as *const c_void, expected, 0) }
    }

    unsafe extern "C" fn union_is_variant(
        host: *mut JitHost,
        opt: *const c_void,
        expected: *const u8,
    ) -> i8 {
        if opt.is_null() {
            return 0;
        }
        let cell = unsafe { &*opt.cast::<JitOptCell>() };
        if i64::from(cell.tag) != abi::TAG_STRUCT {
            return 0;
        }
        unsafe { record_is_named(host, cell.bits as *const c_void, expected, 1) }
    }

    unsafe fn value_eq_tagged(tag: i32, a: i64, b: i64) -> bool {
        if i64::from(tag) == abi::TAG_STRUCT {
            if a == b {
                return true;
            }
            if a == 0 || b == 0 {
                return false;
            }
            let ra = unsafe { &*(a as *const JitRecord) };
            let rb = unsafe { &*(b as *const JitRecord) };
            if ra.name != rb.name
                || ra.variant != rb.variant
                || ra.backing.len() != rb.backing.len()
            {
                return false;
            }
            ra.backing.iter().zip(rb.backing.iter()).all(|(fa, fb)| {
                fa.tag == fb.tag && unsafe { value_eq_tagged(fa.tag, fa.bits, fb.bits) }
            })
        } else if i64::from(tag) == abi::TAG_TEXT {
            unsafe { read_clif_text(a as *const u8) == read_clif_text(b as *const u8) }
        } else if i64::from(tag) == abi::TAG_LIST {
            if a == b {
                return true;
            }
            if a == 0 || b == 0 {
                return false;
            }
            let la = unsafe { &*(a as *const JitList) };
            let lb = unsafe { &*(b as *const JitList) };
            la.backing.len() == lb.backing.len()
                && la.backing.iter().zip(lb.backing.iter()).all(|(ca, cb)| {
                    ca.tag == cb.tag && unsafe { value_eq_tagged(ca.tag, ca.bits, cb.bits) }
                })
        } else {
            a == b
        }
    }

    unsafe extern "C" fn record_eq(_: *mut JitHost, a: *const c_void, b: *const c_void) -> i8 {
        i8::from(unsafe { value_eq_tagged(abi::TAG_STRUCT as i32, a as i64, b as i64) })
    }

    unsafe extern "C" fn list_eq(_: *mut JitHost, a: *const c_void, b: *const c_void) -> i8 {
        i8::from(unsafe { value_eq_tagged(abi::TAG_LIST as i32, a as i64, b as i64) })
    }

    unsafe extern "C" fn union_eq(_: *mut JitHost, a: *const c_void, b: *const c_void) -> i8 {
        if a.is_null() && b.is_null() {
            return 1;
        }
        if a.is_null() || b.is_null() {
            return 0;
        }
        let ca = unsafe { &*a.cast::<JitOptCell>() };
        let cb = unsafe { &*b.cast::<JitOptCell>() };
        i8::from(ca.tag == cb.tag && unsafe { value_eq_tagged(ca.tag, ca.bits, cb.bits) })
    }

    unsafe extern "C" fn list_new(host: *mut JitHost) -> *mut c_void {
        let mut list = JitList::new_boxed();
        let ptr: *mut JitList = &raw mut *list;
        unsafe { &*host }.inner.lock().unwrap().lists.push(list);
        ptr.cast()
    }

    unsafe extern "C" fn list_push(_: *mut JitHost, list: *mut c_void, tag: i32, bits: i64) {
        let list = unsafe { &mut *list.cast::<JitList>() };
        list.backing.push(FaberClifListCell { tag, _pad: 0, bits });
        list.sync();
    }

    unsafe extern "C" fn list_get(host: *mut JitHost, list: *const c_void, index: i64) -> i64 {
        let list = unsafe { &*list.cast::<JitList>() };
        if index < 0 {
            unsafe { handle_trap(host, "expected non-negative integer index") };
        }
        let idx = usize::try_from(index).unwrap();
        if idx >= list.backing.len() {
            unsafe { handle_trap(host, "array index out of bounds") };
        }
        list.backing[idx].bits
    }

    unsafe extern "C" fn list_set(
        host: *mut JitHost,
        list: *mut c_void,
        index: i64,
        tag: i32,
        bits: i64,
    ) {
        let list = unsafe { &mut *list.cast::<JitList>() };
        if index < 0 {
            unsafe { handle_trap(host, "expected non-negative integer index") };
        }
        let idx = usize::try_from(index).unwrap();
        if idx >= list.backing.len() {
            unsafe { handle_trap(host, "array index out of bounds") };
        }
        list.backing[idx] = FaberClifListCell { tag, _pad: 0, bits };
        list.sync();
    }

    unsafe extern "C" fn list_len(_: *mut JitHost, list: *const c_void) -> i64 {
        let list = unsafe { &*list.cast::<JitList>() };
        i64::try_from(list.backing.len()).unwrap_or(i64::MAX)
    }

    unsafe fn dup_tagged(host: *mut JitHost, tag: i32, bits: i64) -> i64 {
        if i64::from(tag) == abi::TAG_LIST && bits != 0 {
            let src = unsafe { &*(bits as *const JitList) };
            let mut copy = JitList::new_boxed();
            for cell in &src.backing {
                let dup_bits = unsafe { dup_tagged(host, cell.tag, cell.bits) };
                copy.backing.push(FaberClifListCell {
                    tag: cell.tag,
                    _pad: 0,
                    bits: dup_bits,
                });
            }
            copy.sync();
            let ptr: *mut JitList = &raw mut *copy;
            unsafe { &*host }.inner.lock().unwrap().lists.push(copy);
            ptr as i64
        } else if i64::from(tag) == abi::TAG_STRUCT && bits != 0 {
            let src = unsafe { &*(bits as *const JitRecord) };
            let mut copy = JitRecord::new_boxed(src.name.clone(), src.variant);
            for field in &src.backing {
                let dup_bits = if field.initialized != 0 {
                    unsafe { dup_tagged(host, field.tag, field.bits) }
                } else {
                    field.bits
                };
                copy.backing.push(FaberClifRecordField {
                    name: field.name,
                    tag: field.tag,
                    initialized: field.initialized,
                    bits: dup_bits,
                });
            }
            copy.sync();
            let ptr: *mut JitRecord = &raw mut *copy;
            unsafe { &*host }.inner.lock().unwrap().records.push(copy);
            ptr as i64
        } else if i64::from(tag) == abi::TAG_OPT && bits != 0 {
            let src = unsafe { &*(bits as *const JitOptCell) };
            let dup_bits = unsafe { dup_tagged(host, src.tag, src.bits) };
            unsafe { &*host }
                .inner
                .lock()
                .unwrap()
                .alloc_opt(src.tag, dup_bits) as i64
        } else {
            bits
        }
    }

    unsafe extern "C" fn duplicate(host: *mut JitHost, tag: i32, bits: i64) -> i64 {
        unsafe { dup_tagged(host, tag, bits) }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct WideLimbsHeader {
        bits: u16,
        signed: u8,
        is_bits: u8,
        limb_count: u32,
    }

    unsafe fn write_wide_i128(out: *mut u8, bits: i32, signed: i32, is_bits: i32, value: i128) {
        let bits_u16 = u16::try_from(bits.max(1)).unwrap_or(128);
        let limb_count = usize::from(bits_u16).div_ceil(64);
        let header = WideLimbsHeader {
            bits: bits_u16,
            signed: u8::from(signed != 0),
            is_bits: u8::from(is_bits != 0),
            limb_count: u32::try_from(limb_count).unwrap(),
        };
        let raw = value.cast_unsigned();
        let fill = if signed != 0 && is_bits == 0 && value < 0 {
            u64::MAX
        } else {
            0
        };
        unsafe {
            out.cast::<WideLimbsHeader>().write(header);
            let limbs = out.add(8).cast::<u64>();
            for i in 0..limb_count {
                let word = match i {
                    0 => raw as u64,
                    1 => (raw >> 64) as u64,
                    _ => fill,
                };
                limbs.add(i).write(word);
            }
        }
    }

    unsafe fn read_wide_i128(ptr: *const u8) -> (WideLimbsHeader, i128) {
        let header = unsafe { *ptr.cast::<WideLimbsHeader>() };
        let limbs = unsafe {
            std::slice::from_raw_parts(ptr.add(8).cast::<u64>(), header.limb_count as usize)
        };
        let lo = u128::from(*limbs.first().unwrap_or(&0));
        let hi = u128::from(*limbs.get(1).unwrap_or(&0));
        let mut val = (hi << 64) | lo;
        let bits = u32::from(header.bits);
        if bits < 128 {
            let mask = (1u128 << bits) - 1;
            val &= mask;
            if header.signed != 0 && header.is_bits == 0 && ((val >> (bits - 1)) & 1) != 0 {
                val |= !mask;
            }
        }
        (header, val.cast_signed())
    }

    extern "C" fn wide_mul(_: *mut JitHost, a_lo: i64, a_hi: i64, b_lo: i64, b_hi: i64) -> i64 {
        let a = (i128::from(a_hi) << 64) | i128::from(a_lo.cast_unsigned());
        let b = (i128::from(b_hi) << 64) | i128::from(b_lo.cast_unsigned());
        let out = a.wrapping_mul(b);
        WIDE_HI_SLOT.with(|slot| slot.set((out >> 64) as i64));
        out as i64
    }

    extern "C" fn wide_div(
        _: *mut JitHost,
        a_lo: i64,
        a_hi: i64,
        b_lo: i64,
        b_hi: i64,
        rem: i32,
    ) -> i64 {
        let a = (i128::from(a_hi) << 64) | i128::from(a_lo.cast_unsigned());
        let b = (i128::from(b_hi) << 64) | i128::from(b_lo.cast_unsigned());
        let out = if rem != 0 { a % b } else { a / b };
        WIDE_HI_SLOT.with(|slot| slot.set((out >> 64) as i64));
        out as i64
    }

    extern "C" fn wide_hi(_: *mut JitHost) -> i64 {
        WIDE_HI_SLOT.with(Cell::get)
    }

    extern "C" fn parse_status(_: *mut JitHost) -> i32 {
        PARSE_STATUS_SLOT.with(Cell::get)
    }

    unsafe extern "C" fn wide_limbs_from_i64(
        _: *mut JitHost,
        out: *mut u8,
        value: i64,
        bits: i32,
        signed: i32,
        is_bits: i32,
    ) {
        let v = if is_bits != 0 {
            i128::from(value.cast_unsigned())
        } else {
            i128::from(value)
        };
        unsafe { write_wide_i128(out, bits, signed, is_bits, v) };
    }

    unsafe extern "C" fn wide_limbs_from_u64(
        _: *mut JitHost,
        out: *mut u8,
        value: i64,
        bits: i32,
        signed: i32,
        is_bits: i32,
    ) {
        unsafe {
            write_wide_i128(
                out,
                bits,
                signed,
                is_bits,
                i128::from(value.cast_unsigned()),
            )
        };
    }

    unsafe extern "C" fn wide_limbs_from_i128(
        _: *mut JitHost,
        out: *mut u8,
        lo: i64,
        hi: i64,
        bits: i32,
        signed: i32,
        is_bits: i32,
    ) {
        let val = (i128::from(hi) << 64) | i128::from(lo.cast_unsigned());
        unsafe { write_wide_i128(out, bits, signed, is_bits, val) };
    }

    unsafe extern "C" fn wide_limbs_copy(
        _: *mut JitHost,
        dst: *mut u8,
        src: *const u8,
        dst_bits: i32,
    ) {
        let (h, val) = unsafe { read_wide_i128(src) };
        let bits = if dst_bits == 0 {
            i32::from(h.bits)
        } else {
            dst_bits
        };
        unsafe { write_wide_i128(dst, bits, i32::from(h.signed), i32::from(h.is_bits), val) };
    }

    unsafe extern "C" fn wide_limbs_binop(
        _: *mut JitHost,
        out: *mut u8,
        op: i32,
        lhs: *const u8,
        rhs: *const u8,
        dst_bits: i32,
        dst_signed: i32,
    ) {
        let (_, a) = unsafe { read_wide_i128(lhs) };
        let (_, b) = unsafe { read_wide_i128(rhs) };
        let res = match op {
            0 => a.wrapping_add(b),
            1 => a.wrapping_sub(b),
            2 => a.wrapping_mul(b),
            3 => a / b,
            4 => a % b,
            _ => 0,
        };
        unsafe { write_wide_i128(out, dst_bits, dst_signed, 0, res) };
    }

    unsafe extern "C" fn wide_limbs_unop(
        _: *mut JitHost,
        out: *mut u8,
        op: i32,
        operand: *const u8,
        dst_bits: i32,
        dst_signed: i32,
    ) {
        let (_, a) = unsafe { read_wide_i128(operand) };
        let res = match op {
            0 => a.wrapping_neg(),
            1 => !a,
            2 => a.wrapping_abs(),
            3 => a.max(0),
            _ => a,
        };
        unsafe { write_wide_i128(out, dst_bits, dst_signed, 0, res) };
    }

    unsafe extern "C" fn wide_limbs_to_narrow_store(
        host: *mut JitHost,
        operand: *const u8,
        lo_lo: i64,
        lo_hi: i64,
        hi_lo: i64,
        hi_hi: i64,
        policy: i32,
        trap_ptr: *const u8,
        trap_len: i64,
    ) -> i64 {
        let lo = (i128::from(lo_hi) << 64) | i128::from(lo_lo.cast_unsigned());
        let hi = (i128::from(hi_hi) << 64) | i128::from(hi_lo.cast_unsigned());
        let (_, val) = unsafe { read_wide_i128(operand) };
        let result = match policy {
            1 => {
                let width = hi.wrapping_sub(lo).wrapping_add(1);
                let shifted = (val - lo).rem_euclid(width);
                lo + shifted
            }
            2 => val.clamp(lo, hi),
            _ => {
                if val < lo || val > hi {
                    if trap_len > 0 {
                        let kind = unsafe { read_raw_utf8(trap_ptr, trap_len) };
                        unsafe {
                            handle_trap(
                                host,
                                &format!("value {val} does not fit in {kind} (integer overflow)"),
                            )
                        };
                    }
                    PARSE_STATUS_SLOT.with(|s| s.set(1));
                    WIDE_HI_SLOT.with(|slot| slot.set(0));
                    return 0;
                }
                val
            }
        };
        PARSE_STATUS_SLOT.with(|s| s.set(0));
        WIDE_HI_SLOT.with(|slot| slot.set((result >> 64) as i64));
        result as i64
    }

    extern "C" fn unexpected_wide_call() -> ! {
        std::process::abort();
    }

    unsafe extern "C" fn trap(host: *mut JitHost, ptr: *const u8, len: i64) -> ! {
        let msg = unsafe { read_raw_utf8(ptr, len) };
        unsafe { handle_trap(host, &msg) }
    }

    unsafe extern "C" fn trap_store(
        host: *mut JitHost,
        value: i64,
        suffix_ptr: *const u8,
        suffix_len: i64,
        unsigned: i8,
    ) -> ! {
        let suffix = unsafe { read_raw_utf8(suffix_ptr, suffix_len) };
        let rendered = if unsigned != 0 {
            value.cast_unsigned().to_string()
        } else {
            value.to_string()
        };
        unsafe { handle_trap(host, &format!("value {rendered} does not fit in {suffix}")) }
    }

    unsafe extern "C" fn trap_store_wide(
        host: *mut JitHost,
        lo: i64,
        hi: i64,
        suffix_ptr: *const u8,
        suffix_len: i64,
        unsigned: i8,
    ) -> ! {
        let suffix = unsafe { read_raw_utf8(suffix_ptr, suffix_len) };
        let val = (i128::from(hi) << 64) | i128::from(lo.cast_unsigned());
        let rendered = if unsigned != 0 {
            val.cast_unsigned().to_string()
        } else {
            val.to_string()
        };
        unsafe { handle_trap(host, &format!("value {rendered} does not fit in {suffix}")) }
    }

    unsafe extern "C" fn trap_float_store(
        host: *mut JitHost,
        value: f64,
        suffix_ptr: *const u8,
        suffix_len: i64,
    ) -> ! {
        let suffix = unsafe { read_raw_utf8(suffix_ptr, suffix_len) };
        unsafe { handle_trap(host, &format!("value {value} does not fit in {suffix}")) }
    }

    unsafe extern "C" fn trap_conversion_fault(
        host: *mut JitHost,
        from_ptr: *const u8,
        from_len: i64,
        to_ptr: *const u8,
        to_len: i64,
    ) -> ! {
        let from = unsafe { read_raw_utf8(from_ptr, from_len) };
        let to = unsafe { read_raw_utf8(to_ptr, to_len) };
        unsafe { handle_trap(host, &format!("conversion failed from {from} to {to}")) }
    }

    unsafe extern "C" fn abort_text(host: *mut JitHost, text: *const u8) -> ! {
        let msg = if text.is_null() {
            String::new()
        } else {
            unsafe { read_clif_text(text) }
        };
        unsafe { handle_trap(host, &msg) }
    }

    fn symbols() -> Vec<(&'static str, *const u8)> {
        vec![
            (
                abi::SET_DISPLAY_TOKENS.name,
                set_display_tokens as *const u8,
            ),
            (abi::CALL_ENTER.name, call_boundary as *const u8),
            (abi::CALL_LEAVE.name, call_boundary as *const u8),
            (abi::SERMO_OPEN.name, console_open as *const u8),
            (abi::SERMO_SEND.name, console_send as *const u8),
            (abi::TEXT_FROM_I64.name, text_from_i64 as *const u8),
            (abi::TEXT_FROM_F64.name, text_from_f64 as *const u8),
            (abi::TEXT_FROM_BOOL.name, text_from_bool as *const u8),
            (abi::TEXT_FROM_WIDE.name, text_from_wide as *const u8),
            (abi::TEXT_CONCAT.name, text_concat as *const u8),
            (abi::TEXT_EQ.name, text_eq as *const u8),
            (abi::OPT_SOME.name, opt_some as *const u8),
            (abi::OPT_BITS.name, opt_bits as *const u8),
            (abi::OPT_BITS_OR.name, opt_bits_or as *const u8),
            (abi::OPT_EQ.name, union_eq as *const u8),
            (abi::UNION_HAS_TAG.name, union_has_tag as *const u8),
            (abi::UNION_IS_STRUCT.name, union_is_struct as *const u8),
            (abi::UNION_IS_VARIANT.name, union_is_variant as *const u8),
            (abi::RECORD_NEW.name, record_new as *const u8),
            (abi::RECORD_NEW_WIDE.name, record_new_wide as *const u8),
            (abi::RECORD_SET.name, record_set as *const u8),
            (abi::RECORD_GET.name, record_get as *const u8),
            (abi::RECORD_IS_NAMED.name, record_is_named as *const u8),
            (abi::RECORD_EQ.name, record_eq as *const u8),
            (abi::DUPLICATE.name, duplicate as *const u8),
            (abi::LIST_NEW.name, list_new as *const u8),
            (abi::LIST_PUSH.name, list_push as *const u8),
            (abi::LIST_GET.name, list_get as *const u8),
            (abi::LIST_SET.name, list_set as *const u8),
            (abi::LIST_LEN.name, list_len as *const u8),
            (abi::LIST_EQ.name, list_eq as *const u8),
            (abi::WIDE_MUL.name, wide_mul as *const u8),
            (abi::WIDE_DIV.name, wide_div as *const u8),
            (abi::WIDE_HI.name, wide_hi as *const u8),
            (abi::PARSE_STATUS.name, parse_status as *const u8),
            (
                abi::WIDE_LIMBS_FROM_I64.name,
                wide_limbs_from_i64 as *const u8,
            ),
            (
                abi::WIDE_LIMBS_FROM_U64.name,
                wide_limbs_from_u64 as *const u8,
            ),
            (
                abi::WIDE_LIMBS_FROM_I128.name,
                wide_limbs_from_i128 as *const u8,
            ),
            (abi::WIDE_LIMBS_COPY.name, wide_limbs_copy as *const u8),
            (abi::WIDE_LIMBS_BINOP.name, wide_limbs_binop as *const u8),
            (abi::WIDE_LIMBS_UNOP.name, wide_limbs_unop as *const u8),
            (
                abi::WIDE_LIMBS_STORE.name,
                unexpected_wide_call as *const u8,
            ),
            (
                abi::WIDE_LIMBS_TO_NARROW_STORE.name,
                wide_limbs_to_narrow_store as *const u8,
            ),
            (
                abi::WIDE_LIMBS_TO_INF.name,
                unexpected_wide_call as *const u8,
            ),
            (
                abi::WIDE_LIMBS_FROM_INF.name,
                unexpected_wide_call as *const u8,
            ),
            (abi::INF_INT.name, unexpected_wide_call as *const u8),
            (abi::INF_BINARY.name, unexpected_wide_call as *const u8),
            (abi::INF_RELEASE.name, unexpected_wide_call as *const u8),
            (abi::TRAP.name, trap as *const u8),
            (abi::TRAP_TEXT.name, abort_text as *const u8),
            (abi::TRAP_FAULT.name, trap_conversion_fault as *const u8),
            (abi::TRAP_CONVERSION.name, trap as *const u8),
            (abi::TRAP_CONVERSION_TEXT.name, abort_text as *const u8),
            (abi::TRAP_STORE.name, trap_store as *const u8),
            (abi::TRAP_STORE_WIDE.name, trap_store_wide as *const u8),
            (abi::TRAP_FLOAT_STORE.name, trap_float_store as *const u8),
            (
                abi::TRAP_CONVERSION_FAULT.name,
                trap_conversion_fault as *const u8,
            ),
            (abi::ABORT_TEXT.name, abort_text as *const u8),
        ]
    }

    fn with_param_locals<'a, R>(
        validated: &ValidatedMir<'a>,
        run: impl FnOnce(&ValidatedMir<'_>) -> R,
    ) -> R {
        let needs_fix = validated.program().functions.iter().any(|f| {
            f.params
                .iter()
                .any(|p| !f.locals.iter().any(|l| l.id == p.local))
        });
        if !needs_fix {
            return run(validated);
        }
        let mut program = validated.program().clone();
        for f in &mut program.functions {
            for p in &f.params {
                if !f.locals.iter().any(|l| l.id == p.local) {
                    f.locals.push(radix_mir::MirLocal {
                        id: p.local,
                        name: p.name,
                        ty: p.ty,
                        mutable: false,
                        span: p.span,
                    });
                }
            }
        }
        let revalidated = ValidatedMir::new(program, validated.validation().clone())
            .expect("param-local normalized MIR validates");
        run(&revalidated)
    }

    pub(crate) fn eval_value(
        validated: &ValidatedMir<'_>,
        interner: &Interner,
        func: MirFunctionId,
    ) -> ClifValue {
        with_param_locals(validated, |validated| {
            let syms = symbols();
            let image = radix_mir_clif::emit_jit_value(validated, interner, &syms, func)
                .unwrap_or_else(|err| panic!("CLIF JIT value compile failed: {err:?}"));
            let mut host = JitHost::new(None);
            let mut out = [0i64; 2];
            // SAFETY: value_entry writes [tag, bits] into `out`.
            let status = unsafe { (image.value_entry())((&raw mut host).cast(), out.as_mut_ptr()) };
            assert_eq!(status, 0, "CLIF JIT value entry returned non-zero {status}");
            match out[0] {
                t if t == abi::TAG_INT || t == abi::TAG_U64 => ClifValue::Int(out[1]),
                t if t == abi::TAG_FLOAT || t == abi::TAG_FLOAT32 => {
                    ClifValue::Float(f64::from_bits(out[1].cast_unsigned()))
                }
                t if t == abi::TAG_BOOL => ClifValue::Bool(out[1] != 0),
                t if t == abi::TAG_BITS || t >= abi::TAG_BITS_WIDTH_BASE => {
                    ClifValue::Bits(out[1].cast_unsigned())
                }
                t if t == abi::TAG_OPT && out[1] == 0 => ClifValue::Nil,
                other => ClifValue::Other(other, out[1]),
            }
        })
    }

    pub(crate) fn run_io(
        validated: &ValidatedMir<'_>,
        interner: &Interner,
        func: MirFunctionId,
    ) -> (Vec<String>, Vec<String>) {
        with_param_locals(validated, |validated| {
            let syms = symbols();
            let image = radix_mir_clif::emit_jit_function(validated, interner, &syms, None, func)
                .unwrap_or_else(|err| panic!("CLIF JIT function compile failed: {err:?}"));
            let mut host = JitHost::new(None);
            // SAFETY: incipit takes `&mut JitHost` as hidden arena and returns i32 status.
            let status = unsafe { (image.incipit())((&raw mut host).cast()) };
            assert_eq!(status, 0, "CLIF JIT function returned non-zero {status}");
            let inner = host.inner.lock().unwrap();
            (inner.stdout_lines.clone(), inner.stderr_lines.clone())
        })
    }

    pub(crate) fn assert_traps(
        validated: &ValidatedMir<'_>,
        interner: &Interner,
        func: MirFunctionId,
        value_mode: bool,
        expected_substr: Option<&str>,
    ) {
        let ordinal = TRAP_ORDINAL.with(|cell| {
            let n = cell.get();
            cell.set(n + 1);
            n
        });
        if let Ok(target) = std::env::var(CHILD_CASE_ENV) {
            if target.parse::<usize>().ok() != Some(ordinal) {
                return;
            }
            with_param_locals(validated, |validated| {
                let syms = symbols();
                let mut host = JitHost::new(Some(TRAP_CHILD_EXIT));
                if value_mode {
                    let image = radix_mir_clif::emit_jit_value(validated, interner, &syms, func)
                        .unwrap_or_else(|err| {
                            panic!("CLIF JIT trap value compile failed: {err:?}")
                        });
                    let mut out = [0i64; 2];
                    let status =
                        unsafe { (image.value_entry())((&raw mut host).cast(), out.as_mut_ptr()) };
                    panic!(
                        "expected CLIF JIT trap, but value entry returned status {status} out={out:?}"
                    );
                } else {
                    let image =
                        radix_mir_clif::emit_jit_function(validated, interner, &syms, None, func)
                            .unwrap_or_else(|err| {
                                panic!("CLIF JIT trap fn compile failed: {err:?}")
                            });
                    let status = unsafe { (image.incipit())((&raw mut host).cast()) };
                    panic!("expected CLIF JIT trap, but fn entry returned status {status}");
                }
            });
            return;
        }
        let test_name = std::thread::current()
            .name()
            .expect("libtest sets thread name to full test path")
            .to_owned();
        let output = Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg(&test_name)
            .arg("--nocapture")
            .env(CHILD_CASE_ENV, ordinal.to_string())
            .output()
            .expect("spawn CLIF JIT trap child");
        assert_eq!(
            output.status.code(),
            Some(TRAP_CHILD_EXIT),
            "{test_name} trap case #{ordinal} did not trap cleanly: stdout={:?}, stderr={:?}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        if let Some(substr) = expected_substr {
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                stdout.contains(substr),
                "{test_name} trap case #{ordinal}: expected trap containing {substr:?}, got stdout={stdout:?}",
            );
        }
    }
}

fn assert_parity(types: &TypeTable, program: MirProgram) {
    let interner = Interner::new();
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mir = ValidatedMir::new(program, ctx).expect("validated mir");
    let lir = lower_program(&mir).expect("lower");
    let lir = validate(&lir).expect("lir validate");
    let lir_out = run(&lir, FuncId(0), &[Scalar::Ptr(0)], &mut NoopHost).expect("oracle");
    match lir_out {
        Outcome::Returned(scalars) => {
            if clif_jit::in_trap_child() {
                return;
            }
            assert_eq!(scalars.len(), 1, "one scalar result");
            let clif_val = clif_jit::eval_value(&mir, &interner, MirFunctionId(0));
            assert!(
                clif_jit::values_match(clif_val, &scalars[0]),
                "clif {clif_val:?} lir {:?}",
                scalars[0]
            );
        }
        Outcome::Trapped { .. } => {
            clif_jit::assert_traps(&mir, &interner, MirFunctionId(0), true, None);
        }
    }
}

fn span() -> Span {
    Span::default()
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: span(),
    }
}

fn place(id: u32) -> MirPlace {
    MirPlace::local(MirLocalId(id))
}

fn assign(dst: u32, value: MirValue) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: place(dst),
            value,
        },
        span: span(),
    }
}

fn ret(id: u32) -> MirTerminator {
    MirTerminator {
        kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(id)))),
        span: span(),
    }
}

fn bin_const(ty: MirType, op: MirBinOp, lhs: MirConstant, rhs: MirConstant) -> MirProgram {
    let value = MirValue {
        id: MirValueId(0),
        kind: MirValueKind::Binary {
            op,
            lhs: MirOperand::Constant(lhs),
            rhs: MirOperand::Constant(rhs),
        },
        ty,
        span: span(),
    };
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, ty)],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![assign(0, value)],
                terminator: ret(0),
                span: span(),
            }],
            return_ty: ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    }
}

fn unary_const(ty: MirType, op: MirUnOp, operand: MirConstant) -> MirProgram {
    let value = MirValue {
        id: MirValueId(0),
        kind: MirValueKind::Unary {
            op,
            operand: MirOperand::Constant(operand),
        },
        ty,
        span: span(),
    };
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, ty)],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![assign(0, value)],
                terminator: ret(0),
                span: span(),
            }],
            return_ty: ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    }
}

fn values_match(value: clif_jit::ClifValue, scalar: &Scalar) -> bool {
    clif_jit::values_match(value, scalar)
}

fn int_ty(types: &mut TypeTable, width: NumericWidth) -> MirType {
    MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, width)))
}

#[test]
fn parity_sat_mul_and_mul_ovf() {
    let mut types = TypeTable::new();
    let sat = MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::I32)));
    assert_parity(
        &types,
        bin_const(
            sat,
            MirBinOp::Mul,
            MirConstant::Int(40_000),
            MirConstant::Int(40_000),
        ),
    );
    assert_parity(
        &types,
        bin_const(
            sat,
            MirBinOp::Mul,
            MirConstant::Int(-40_000),
            MirConstant::Int(40_000),
        ),
    );
    let u64ty = int_ty(&mut types, NumericWidth::U64);
    assert_overflow_trap(
        &types,
        bin_const(
            u64ty,
            MirBinOp::Mul,
            MirConstant::UInt(u64::MAX),
            MirConstant::UInt(2),
        ),
    );
    let i64ty = int_ty(&mut types, NumericWidth::I64);
    assert_overflow_trap(
        &types,
        bin_const(
            i64ty,
            MirBinOp::Mul,
            MirConstant::Int(i64::MAX),
            MirConstant::Int(2),
        ),
    );
    let sat_i8 = MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::I8)));
    assert_returned(
        &types,
        bin_const(
            sat_i8,
            MirBinOp::Mul,
            MirConstant::Int(20),
            MirConstant::Int(20),
        ),
        Scalar::I8(127),
    );
}

fn assert_returned(types: &TypeTable, program: MirProgram, scalar: Scalar) {
    let interner = Interner::new();
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mir = ValidatedMir::new(program, ctx).expect("validated mir");
    let lir = lower_program(&mir).expect("lower");
    let lir = validate(&lir).expect("lir validate");
    assert_eq!(
        run(&lir, FuncId(0), &[Scalar::Ptr(0)], &mut NoopHost).expect("oracle"),
        Outcome::Returned(vec![scalar])
    );
}

fn assert_overflow_trap(types: &TypeTable, program: MirProgram) {
    let interner = Interner::new();
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mir = ValidatedMir::new(program, ctx).expect("validated mir");
    if !clif_jit::in_trap_child() {
        let lir = lower_program(&mir).expect("lower");
        let lir = validate(&lir).expect("lir validate");
        let lir_out = run(&lir, FuncId(0), &[Scalar::Ptr(0)], &mut NoopHost).expect("oracle");
        assert!(
            matches!(
                lir_out,
                Outcome::Trapped {
                    kind: TrapKind::StoreOverflow,
                    ..
                }
            ),
            "{lir_out:?}"
        );
    }
    clif_jit::assert_traps(&mir, &interner, MirFunctionId(0), true, Some("overflow"));
}

/// Assert `TrapKind::StoreOverflow` on the LIR oracle for bare narrow-slot `Assign`
/// statements (where `radix-mir-lower` emits explicit checked stores for CLIF, while
/// `radix-lir-lower` enforces the narrow range directly at the assignment site).
fn assert_narrow_assign_overflow_trap(types: &TypeTable, program: MirProgram) {
    if clif_jit::in_trap_child() {
        return;
    }
    let interner = Interner::new();
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mir = ValidatedMir::new(program, ctx).expect("validated mir");
    let lir = lower_program(&mir).expect("lower");
    let lir = validate(&lir).expect("lir validate");
    let lir_out = run(&lir, FuncId(0), &[Scalar::Ptr(0)], &mut NoopHost).expect("oracle");
    assert!(
        matches!(
            lir_out,
            Outcome::Trapped {
                kind: TrapKind::StoreOverflow,
                ..
            }
        ),
        "{lir_out:?}"
    );
}

#[test]
fn parity_relu_cmp_shl_and_narrow() {
    let mut types = TypeTable::new();
    let f64ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F64)));
    // CLIF currently declines `MirUnOp::Relu` on Float (`clif_unary_operation_on_not_yet`);
    // verify exact IEEE 754 bit outcomes directly on the LIR oracle.
    for (operand, expected) in [
        (MirConstant::Float(0.0), 0.0_f64),
        (MirConstant::Float(-0.0), 0.0_f64),
        (MirConstant::Float(f64::INFINITY), f64::INFINITY),
        (MirConstant::Float(f64::NEG_INFINITY), 0.0_f64),
        (MirConstant::Float(f64::NAN), 0.0_f64),
        (MirConstant::Float(-3.5), 0.0_f64),
    ] {
        let interner = Interner::new();
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let mir = ValidatedMir::new(unary_const(f64ty, MirUnOp::Relu, operand.clone()), ctx)
            .expect("validated mir");
        let lir = lower_program(&mir).expect("lower");
        let lir = validate(&lir).expect("lir validate");
        let Outcome::Returned(scalars) =
            run(&lir, FuncId(0), &[Scalar::Ptr(0)], &mut NoopHost).expect("oracle")
        else {
            panic!("expected returned f64 for Relu({operand:?})");
        };
        let [Scalar::F64(actual)] = scalars.as_slice() else {
            panic!("expected single F64 scalar, got {scalars:?}");
        };
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "Relu({operand:?}): actual={actual} expected={expected}"
        );
    }
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    assert_parity(
        &types,
        bin_const(
            bool_ty,
            MirBinOp::Lt,
            MirConstant::Int(-1),
            MirConstant::UInt(1),
        ),
    );
    let i8ty = int_ty(&mut types, NumericWidth::I8);
    assert_narrow_assign_overflow_trap(
        &types,
        bin_const(
            i8ty,
            MirBinOp::Shl,
            MirConstant::Int(64),
            MirConstant::Int(1),
        ),
    );
    let sat_i8 = MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::I8)));
    assert_returned(
        &types,
        bin_const(
            sat_i8,
            MirBinOp::Shl,
            MirConstant::Int(64),
            MirConstant::Int(1),
        ),
        Scalar::I8(127),
    );
    let narrow = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::UnsignedBits(7))));
    assert_parity(
        &types,
        bin_const(
            narrow,
            MirBinOp::Add,
            MirConstant::UInt(100),
            MirConstant::UInt(50),
        ),
    );
    let signed_narrow =
        MirType::semantic(types.intern(Type::ModularWord(NumericWidth::SignedBits(7))));
    assert_parity(
        &types,
        bin_const(
            signed_narrow,
            MirBinOp::Add,
            MirConstant::Int(60),
            MirConstant::Int(20),
        ),
    );
}

#[test]
fn parity_float_arith_and_switch_and_calls() {
    let mut types = TypeTable::new();
    let f64ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F64)));
    assert_parity(
        &types,
        bin_const(
            f64ty,
            MirBinOp::Div,
            MirConstant::Float(-0.0),
            MirConstant::Float(0.0),
        ),
    );
    assert_parity(
        &types,
        bin_const(
            f64ty,
            MirBinOp::Add,
            MirConstant::Float(f64::NAN),
            MirConstant::Float(1.0),
        ),
    );

    let u8ty = int_ty(&mut types, NumericWidth::U8);
    let i64ty = MirType::semantic(types.primitive(Primitive::Int));
    let program = switch_program(
        &types,
        u8ty,
        i64ty,
        MirConstant::UInt(200),
        vec![(MirConstant::UInt(200), 1)],
        0,
    );
    assert_parity(&types, program);

    let fprog = switch_program(
        &types,
        f64ty,
        i64ty,
        MirConstant::Float(-0.0),
        vec![(MirConstant::Float(0.0), 7)],
        3,
    );
    assert_parity(&types, fprog);
    let nan_prog = switch_program(
        &types,
        f64ty,
        i64ty,
        MirConstant::Float(f64::NAN),
        vec![(MirConstant::Float(f64::NAN), 7)],
        3,
    );
    assert_parity(&types, nan_prog);
}

#[test]
fn decoded_wide_switch_lowers_and_validates() {
    use radix_mir::sexp::serde_codec::{decode_validated, encode_document};

    let mut types = TypeTable::new();
    let ret_ty = MirType::semantic(types.primitive(Primitive::Int));
    for width in [
        NumericWidth::SignedBits(65),
        NumericWidth::SignedBits(128),
        NumericWidth::UnsignedBits(65),
        NumericWidth::UnsignedBits(128),
    ] {
        let ty = int_ty(&mut types, width);
        let program = switch_program(
            &types,
            ty,
            ret_ty,
            MirConstant::Int(1),
            vec![(MirConstant::Int(1), 7)],
            0,
        );
        let text = encode_document(&program).expect("encode MIR");
        let mir = decode_validated(&text, MirValidationContext::new(&types))
            .expect("decode and validate MIR");
        let lir = lower_program(&mir).expect("wide switch lowers");
        validate(&lir).expect("wide switch validates");
    }
    for width in [NumericWidth::I64, NumericWidth::U64] {
        let ty = int_ty(&mut types, width);
        let program = switch_program(
            &types,
            ty,
            ret_ty,
            MirConstant::Int(1),
            vec![(MirConstant::Int(1), 7)],
            0,
        );
        let text = encode_document(&program).expect("encode MIR");
        let mir = decode_validated(&text, MirValidationContext::new(&types))
            .expect("decode and validate MIR");
        let lir = lower_program(&mir).expect("64-bit switch lowers");
        validate(&lir).expect("64-bit switch validates");
    }
}

fn switch_program(
    _types: &TypeTable,
    scrut_ty: MirType,
    ret_ty: MirType,
    scrut: MirConstant,
    cases: Vec<(MirConstant, i64)>,
    default_value: i64,
) -> MirProgram {
    let mut blocks = vec![MirBlock {
        id: MirBlockId(0),
        statements: vec![assign(
            0,
            MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Constant(scrut)),
                ty: scrut_ty,
                span: span(),
            },
        )],
        terminator: MirTerminator {
            kind: MirTerminatorKind::Switch {
                value: MirOperand::Place(place(0)),
                cases: cases
                    .iter()
                    .enumerate()
                    .map(|(i, (value, _))| MirSwitchCase {
                        value: value.clone(),
                        target: MirBlockId(u32::try_from(i + 1).unwrap_or(1)),
                    })
                    .collect(),
                default: MirBlockId(u32::try_from(cases.len() + 1).unwrap_or(1)),
            },
            span: span(),
        },
        span: span(),
    }];
    for (i, (_, result)) in cases.iter().enumerate() {
        blocks.push(const_return_block(
            u32::try_from(i + 1).unwrap_or(1),
            ret_ty,
            *result,
        ));
    }
    blocks.push(const_return_block(
        u32::try_from(cases.len() + 1).unwrap_or(1),
        ret_ty,
        default_value,
    ));
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, scrut_ty), local(1, ret_ty)],
            temps: vec![],
            blocks,
            return_ty: ret_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    }
}

fn const_return_block(id: u32, ty: MirType, value: i64) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements: vec![assign(
            1,
            MirValue {
                id: MirValueId(id),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(value))),
                ty,
                span: span(),
            },
        )],
        terminator: ret(1),
        span: span(),
    }
}

#[test]
fn trycall_zero_error_takes_the_error_edge() {
    let types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let program = MirProgram {
        functions: vec![
            MirFunction {
                id: MirFunctionId(0),
                source: Some(radix_hir::DefId(1)),
                name: None,
                params: vec![],
                locals: vec![local(0, int_ty)],
                temps: vec![],
                blocks: vec![
                    MirBlock {
                        id: MirBlockId(0),
                        statements: vec![],
                        terminator: MirTerminator {
                            kind: MirTerminatorKind::TryCall {
                                destination: Some(place(0)),
                                callee: MirCallee::definition(radix_hir::DefId(2)),
                                args: vec![],
                                ok_block: MirBlockId(1),
                                error_place: place(0),
                                error_block: MirBlockId(2),
                            },
                            span: span(),
                        },
                        span: span(),
                    },
                    MirBlock {
                        id: MirBlockId(1),
                        statements: vec![assign(
                            0,
                            MirValue {
                                id: MirValueId(1),
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(0),
                                )),
                                ty: int_ty,
                                span: span(),
                            },
                        )],
                        terminator: ret(0),
                        span: span(),
                    },
                    MirBlock {
                        id: MirBlockId(2),
                        statements: vec![assign(
                            0,
                            MirValue {
                                id: MirValueId(2),
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(1),
                                )),
                                ty: int_ty,
                                span: span(),
                            },
                        )],
                        terminator: ret(0),
                        span: span(),
                    },
                ],
                return_ty: int_ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            },
            MirFunction {
                id: MirFunctionId(1),
                source: Some(radix_hir::DefId(2)),
                name: None,
                params: vec![],
                locals: vec![],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::ReturnError(MirOperand::Constant(
                            MirConstant::Int(0),
                        )),
                        span: span(),
                    },
                    span: span(),
                }],
                return_ty: int_ty,
                error_ty: Some(int_ty),
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            },
        ],
    };
    assert_returned(&types, program, Scalar::I64(1));
}

#[test]
fn parity_narrow_width_shl_and_neg() {
    let mut types = TypeTable::new();
    let trap_signed = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(7),
    )));
    let trap_unsigned = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(7),
    )));
    let wrap_signed =
        MirType::semantic(types.intern(Type::ModularWord(NumericWidth::SignedBits(7))));
    let wrap_unsigned =
        MirType::semantic(types.intern(Type::ModularWord(NumericWidth::UnsignedBits(7))));
    let sat_signed =
        MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::SignedBits(7))));
    let sat_unsigned =
        MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::UnsignedBits(7))));
    // Trapping Shl/Neg overflow the signed[7]/unsigned[7] width (carrier I8 would admit them).
    assert_narrow_assign_overflow_trap(
        &types,
        bin_const(
            trap_signed,
            MirBinOp::Shl,
            MirConstant::Int(60),
            MirConstant::Int(1),
        ),
    );
    assert_narrow_assign_overflow_trap(
        &types,
        bin_const(
            trap_signed,
            MirBinOp::Shl,
            MirConstant::Int(-33),
            MirConstant::Int(1),
        ),
    );
    assert_narrow_assign_overflow_trap(
        &types,
        bin_const(
            trap_unsigned,
            MirBinOp::Shl,
            MirConstant::UInt(100),
            MirConstant::UInt(1),
        ),
    );
    assert_narrow_assign_overflow_trap(
        &types,
        unary_const(trap_signed, MirUnOp::Neg, MirConstant::Int(-64)),
    );
    assert_narrow_assign_overflow_trap(
        &types,
        unary_const(trap_unsigned, MirUnOp::Neg, MirConstant::UInt(100)),
    );
    // In-range trapping results still parity-check against the MIR oracle.
    assert_parity(
        &types,
        bin_const(
            trap_signed,
            MirBinOp::Shl,
            MirConstant::Int(30),
            MirConstant::Int(1),
        ),
    );
    assert_parity(
        &types,
        bin_const(
            trap_unsigned,
            MirBinOp::Shl,
            MirConstant::UInt(63),
            MirConstant::UInt(1),
        ),
    );
    assert_parity(
        &types,
        unary_const(trap_signed, MirUnOp::Neg, MirConstant::Int(-63)),
    );
    assert_parity(
        &types,
        unary_const(trap_unsigned, MirUnOp::Neg, MirConstant::UInt(0)),
    );
    // Wrapping canonicalizes to the narrow width.
    assert_returned(
        &types,
        bin_const(
            wrap_signed,
            MirBinOp::Shl,
            MirConstant::Int(60),
            MirConstant::Int(1),
        ),
        Scalar::I8(-8),
    );
    assert_returned(
        &types,
        bin_const(
            wrap_unsigned,
            MirBinOp::Shl,
            MirConstant::UInt(100),
            MirConstant::UInt(1),
        ),
        Scalar::I8(72),
    );
    assert_returned(
        &types,
        unary_const(wrap_signed, MirUnOp::Neg, MirConstant::Int(-64)),
        Scalar::I8(-64),
    );
    assert_returned(
        &types,
        unary_const(wrap_unsigned, MirUnOp::Neg, MirConstant::UInt(100)),
        Scalar::I8(28),
    );
    // Saturating clamps to width extrema, not carrier extrema.
    assert_returned(
        &types,
        bin_const(
            sat_signed,
            MirBinOp::Shl,
            MirConstant::Int(60),
            MirConstant::Int(1),
        ),
        Scalar::I8(63),
    );
    assert_returned(
        &types,
        bin_const(
            sat_signed,
            MirBinOp::Shl,
            MirConstant::Int(-60),
            MirConstant::Int(1),
        ),
        Scalar::I8(-64),
    );
    assert_returned(
        &types,
        bin_const(
            sat_unsigned,
            MirBinOp::Shl,
            MirConstant::UInt(100),
            MirConstant::UInt(1),
        ),
        Scalar::I8(127),
    );
    assert_parity(
        &types,
        bin_const(
            sat_unsigned,
            MirBinOp::Shl,
            MirConstant::UInt(60),
            MirConstant::UInt(1),
        ),
    );
    assert_returned(
        &types,
        unary_const(sat_signed, MirUnOp::Neg, MirConstant::Int(-64)),
        Scalar::I8(63),
    );
    assert_returned(
        &types,
        unary_const(sat_unsigned, MirUnOp::Neg, MirConstant::UInt(100)),
        Scalar::I8(0),
    );
}

#[test]
fn word_division_and_remainder_parity() {
    let mut types = TypeTable::new();
    let ty = MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64)));
    for op in [
        MirBinOp::DivWord(NumericWidth::I64),
        MirBinOp::ModWord(NumericWidth::I64),
    ] {
        for (lhs, rhs) in [(-7, 3), (7, -3), (7, 3), (i64::MIN, -1), (7, 0)] {
            assert_parity(
                &types,
                bin_const(ty, op, MirConstant::Int(lhs), MirConstant::Int(rhs)),
            );
        }
    }
    let u64ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    for op in [
        MirBinOp::DivWord(NumericWidth::U64),
        MirBinOp::ModWord(NumericWidth::U64),
    ] {
        for (lhs, rhs) in [(u64::MAX, 3), (1_u64 << 63, 7), (7, 3), (7, 0)] {
            assert_parity(
                &types,
                bin_const(u64ty, op, MirConstant::UInt(lhs), MirConstant::UInt(rhs)),
            );
        }
    }
}

#[test]
fn remaining_classified_refusals() {
    use radix_mir::{
        MirClosureEnvironment, MirClosureEnvironmentId, MirDeviceBlockOp, MirIntrinsic,
        MirProvider, MirProviderKind, MirRuntimeCall,
    };
    let mut types = TypeTable::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let float = MirType::semantic(types.primitive(Primitive::Float));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let string = types.primitive(Primitive::String);
    let _optional_string = MirType::semantic(types.intern(Type::Option(string)));
    let u32ty = int_ty(&mut types, NumericWidth::U32);
    let atomic = MirType::semantic(types.atomic(u32ty.semantic_id()));
    let i128ty = int_ty(&mut types, NumericWidth::SignedBits(128));
    types.intern(Type::Rational);
    let shape = types.intern_index(radix_types::IndexExpr::Literal(3));
    let array = MirType::semantic(types.intern(Type::Array(int.semantic_id())));
    let _callable = MirType::semantic(types.function(radix_types::FuncSig {
        type_params: vec![],
        params: vec![],
        ret: int.semantic_id(),
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: true,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let one = types.intern_index(radix_types::IndexExpr::Literal(1));
    let char_ty = MirType::semantic(types.bounded_ascii(one));
    let value_ty = MirType::semantic(types.primitive(Primitive::Value));
    let promise = MirType::semantic(types.intern(Type::Promise(int.semantic_id())));
    let complex = MirType::semantic(types.complex(float.semantic_id()));
    let tensor = MirType::semantic(types.tensor_with_shape(int.semantic_id(), shape));
    let byte = types.intern(Type::Bits(radix_types::BitsWidth::B8));
    let bytes = types.intern(Type::Array(byte));
    let _bytes_ref = MirType::semantic(
        types.intern(Type::Ref(radix_types::SemanticMutability::Immutable, bytes)),
    );
    let vector_byte = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let vector_width = types.intern_index(radix_types::IndexExpr::Literal(4));
    let vector = MirType::semantic(types.vector_with_width(vector_byte, vector_width));
    let vector_result = int_ty(&mut types, NumericWidth::I32);
    let mut interner = Interner::new();
    let symbol = interner.intern("test");
    let check = |program: MirProgram, feature: &str, closure: bool| {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        if closure {
            let id = MirClosureEnvironmentId(0);
            ctx.closure_environments.insert(
                id,
                MirClosureEnvironment {
                    id,
                    function: MirFunctionId(0),
                    value_ty: int,
                    environment_local: MirLocalId(0),
                    captures: vec![],
                },
            );
        }
        let mir = ValidatedMir::new(program, ctx).expect(feature);
        match lower_program(&mir).expect_err(feature) {
            LowerError::Unsupported { feature: got, .. } => assert_eq!(got, feature),
            other => panic!("{feature}: {other:?}"),
        }
    };
    let mut mixed = bin_const(
        boolean,
        MirBinOp::Eq,
        MirConstant::Int(1),
        MirConstant::Float(1.0),
    );
    mixed.functions[0]
        .locals
        .extend([local(1, int), local(2, float)]);
    let block = &mut mixed.functions[0].blocks[0];
    let MirStatementKind::Assign { value, .. } = &mut block.statements[0].kind else {
        unreachable!()
    };
    value.kind = MirValueKind::Binary {
        op: MirBinOp::Eq,
        lhs: MirOperand::Place(place(1)),
        rhs: MirOperand::Place(place(2)),
    };
    for (id, ty, constant) in [
        (2, float, MirConstant::Float(1.0)),
        (1, int, MirConstant::Int(1)),
    ] {
        block.statements.insert(
            0,
            assign(
                id,
                MirValue {
                    id: MirValueId(id),
                    kind: MirValueKind::Operand(MirOperand::Constant(constant)),
                    ty,
                    span: span(),
                },
            ),
        );
    }
    let mut reverse = mixed.clone();
    let MirStatementKind::Assign { value, .. } =
        &mut reverse.functions[0].blocks[0].statements[2].kind
    else {
        unreachable!()
    };
    let MirValueKind::Binary { lhs, rhs, .. } = &mut value.kind else {
        unreachable!()
    };
    std::mem::swap(lhs, rhs);
    for prog in [mixed, reverse] {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
        let lir = lower_program(&validated).expect("mixed int/float cmp lowers");
        let encoded = sexp::encode(&lir).to_string_pretty();
        let decoded = sexp::decode(&encoded).expect("decode");
        assert!(validate(&decoded).is_ok());
        assert!(
            decoded
                .imports
                .iter()
                .any(|imp| imp.name == radix_abi::SYMBOL_INT_FLOAT_COMPARE)
        );
    }

    for (constant, feature) in [
        (MirConstant::String(symbol), "switch-string"),
        (MirConstant::Ascii(symbol), "switch-ascii"),
        (MirConstant::Bytes(vec![1]), "switch-bytes"),
        (
            MirConstant::Regex {
                pattern: symbol,
                flags: None,
            },
            "switch-regex",
        ),
        (MirConstant::Nil, "switch-nil"),
        (MirConstant::Unit, "switch-unit"),
        (
            MirConstant::Magnus("12345678901234567890".into()),
            "switch-magnus",
        ),
        (
            MirConstant::Decimal {
                carrier: 1,
                bits: 32,
                scale: 2,
            },
            "switch-decimal",
        ),
        (MirConstant::Function(MirFunctionId(0)), "switch-function"),
        (
            MirConstant::ShapeSize { shape, axis: None },
            "switch-shape-size",
        ),
        (
            MirConstant::Rational {
                numerator: "1".into(),
                denominator: "2".into(),
            },
            "rational-switch-case",
        ),
    ] {
        check(
            switch_program(
                &types,
                int,
                int,
                MirConstant::Int(1),
                vec![(constant.clone(), 1)],
                0,
            ),
            feature,
            false,
        );
        check(
            switch_program(
                &types,
                float,
                int,
                MirConstant::Float(1.0),
                vec![(constant, 1)],
                0,
            ),
            feature,
            false,
        );
    }
    check(
        switch_program(
            &types,
            int,
            int,
            MirConstant::Int(1),
            vec![(MirConstant::Float(1.0), 1)],
            0,
        ),
        "non-int-switch-case",
        false,
    );
    for constant in [
        MirConstant::Int(1),
        MirConstant::UInt(1),
        MirConstant::Bool(true),
    ] {
        check(
            switch_program(
                &types,
                float,
                int,
                MirConstant::Float(1.0),
                vec![(constant, 1)],
                0,
            ),
            "non-int-switch-case",
            false,
        );
    }
    for (callee, feature, closure) in [
        (
            MirCallee::definition(radix_hir::DefId(900)),
            "external-definition-call",
            false,
        ),
        (
            MirCallee::Definition {
                source: radix_hir::DefId(900),
                type_args: vec![int],
            },
            "generic-definition-call",
            false,
        ),
    ] {
        let mut program = bin_const(int, MirBinOp::Add, MirConstant::Int(1), MirConstant::Int(2));
        program.functions[0].blocks[0].statements.insert(
            0,
            MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(place(0)),
                    callee,
                    args: vec![],
                },
                span: span(),
            },
        );
        check(program, feature, closure);
    }
    let mut lane = bin_const(int, MirBinOp::Add, MirConstant::Int(1), MirConstant::Int(2));
    let mut body = lane.functions[0].clone();
    body.id = MirFunctionId(1);
    body.params.push(MirParam {
        local: MirLocalId(0),
        name: None,
        ty: int,
        mode: MirParamMode::Owned,
        span: span(),
    });
    body.return_ty = void;
    body.blocks[0].statements.clear();
    body.blocks[0].terminator = MirTerminator {
        kind: MirTerminatorKind::Return(None),
        span: span(),
    };
    lane.functions.push(body);
    lane.functions[0].blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::HostLaneLaunch(radix_mir::MirHostLaneLaunch {
                        body: MirFunctionId(1),
                        captures: vec![],
                        min_parallel_lanes: 1,
                    }),
                    args: vec![MirOperand::Constant(MirConstant::Int(2))],
                    return_ty: void,
                },
            },
            span: span(),
        },
    );
    check(lane, "runtime-call-host-lane", false);
    let operand = |n| MirOperand::Constant(MirConstant::Int(n));
    // Preempted by design: host MIR must expand vector intrinsics, and shader
    // functions are refused before their bodies lower. Pin the defensive family.
    assert_eq!(
        emit::intrinsic_family(&MirIntrinsic::VectorOp(radix_mir::MirVectorOp::IntDot {
            a_signed: true,
            b_signed: true,
        })),
        "runtime-call-vector"
    );
    let mut dot = bin_const(
        vector_result,
        MirBinOp::Add,
        MirConstant::Int(1),
        MirConstant::Int(2),
    );
    dot.functions[0]
        .locals
        .extend([local(1, vector), local(2, vector)]);
    dot.functions[0].blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(place(0)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::VectorOp(radix_mir::MirVectorOp::IntDot {
                        a_signed: true,
                        b_signed: true,
                    }),
                    args: vec![MirOperand::Place(place(1)), MirOperand::Place(place(2))],
                    return_ty: vector_result,
                },
            },
            span: span(),
        },
    );
    let errors = ValidatedMir::new(dot.clone(), MirValidationContext::new(&types)).unwrap_err();
    assert!(
        errors
            .iter()
            .any(|err| err.issue == radix_mir::DEFERRED_VECTOR_OP_SURVIVED)
    );
    dot.functions[0].shader_stage = Some(radix_mir::MirKernelShaderStage::Compute);
    check(dot, "shader-stage-function", false);

    // Preempted by design: validated MIR cannot reach the panic arity guard.
    for intrinsic in [MirIntrinsic::Panic, MirIntrinsic::Abort] {
        assert_eq!(emit::intrinsic_family(&intrinsic), "runtime-call-panic");
        for args in [vec![], vec![operand(1), operand(2)]] {
            let mut program =
                bin_const(int, MirBinOp::Add, MirConstant::Int(1), MirConstant::Int(2));
            program.functions[0].blocks[0].statements.insert(
                0,
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: intrinsic.clone(),
                            args,
                            return_ty: MirType::semantic(types.primitive(Primitive::Never)),
                        },
                    },
                    span: span(),
                },
            );
            let errors = ValidatedMir::new(program, MirValidationContext::new(&types)).unwrap_err();
            assert!(
                errors
                    .iter()
                    .any(|err| err.issue
                        == "mir_validation_panic_runtime_call_expects_1_mir_arguments"),
                "{errors:?}"
            );
        }
    }
    let cases = vec![
        (
            MirIntrinsic::Panic,
            vec![MirOperand::Place(place(2))],
            MirType::semantic(types.primitive(Primitive::Never)),
            "runtime-call-panic-format",
        ),
        (
            MirIntrinsic::TypeCheck(radix_mir::MirTypeCheckOp {
                positive: true,
                ty: char_ty,
            }),
            vec![MirOperand::Place(place(2))],
            boolean,
            "runtime-call-type-check",
        ),
        (
            MirIntrinsic::Scan(radix_mir::MirScanOp {
                ordered: false,
                op: radix_mir::MirReduceOp::Sum,
                total: radix_mir::MirScanTotal::Inclusive,
                reverse: false,
                rank: 1,
                term_ty: int,
                result_element_ty: int,
                term_captures: 0,
                group: None,
            }),
            vec![
                MirOperand::Place(place(2)),
                MirOperand::Constant(MirConstant::Function(MirFunctionId(1))),
            ],
            tensor,
            "runtime-call-scan",
        ),
        (
            MirIntrinsic::ThreadReduce(radix_mir::MirFilumReduceOp {
                virtual_domain: None,
                ordered: false,
                op: radix_mir::MirReduceOp::Sum,
                form: radix_mir::MirFilumForm::Declared,
                filum_binder: None,
                term_binder: MirLocalId(0),
                term_binder_name: None,
                coordinates: vec![],
                lane_width: 32,
                term_body: vec![],
                term_captures: None,
                term_result: MirLocalId(0),
                term_ty: int,
                group: None,
            }),
            vec![MirOperand::Place(place(2))],
            int,
            "runtime-call-thread",
        ),
        (
            MirIntrinsic::Gradient(radix_mir::MirGradientOp::Zero),
            vec![MirOperand::Place(place(2))],
            void,
            "runtime-call-gradient",
        ),
        (
            MirIntrinsic::Assert,
            vec![MirOperand::Constant(MirConstant::Bool(true)), operand(1)],
            void,
            "runtime-call-assert",
        ),
        (
            MirIntrinsic::ChannelSetOpener,
            vec![],
            void,
            "runtime-call-channel",
        ),
        (
            MirIntrinsic::DeviceBlock(MirDeviceBlockOp::Deliver { sync: false }),
            vec![],
            void,
            "runtime-call-device",
        ),
        (
            MirIntrinsic::GpuBuiltin(radix_types::MirKernelBuiltin::GlobalInvocationX),
            vec![],
            u32ty,
            "runtime-call-gpu",
        ),
        (
            MirIntrinsic::Provider(MirProvider {
                kind: MirProviderKind::Package,
                module: vec![],
                name: symbol,
            }),
            vec![],
            int,
            "runtime-call-provider",
        ),
    ];
    for (intrinsic, args, return_ty, feature) in cases {
        let mut program = bin_const(int, MirBinOp::Add, MirConstant::Int(1), MirConstant::Int(2));
        match feature {
            "runtime-call-collection" | "runtime-call-gradient" => {
                program.functions[0].locals.push(local(2, array))
            }
            "runtime-call-type-check" => program.functions[0].locals.push(local(2, value_ty)),
            "runtime-call-format" => program.functions[0].locals.push(local(2, i128ty)),
            "runtime-call-panic-format" => program.functions[0]
                .locals
                .push(local(2, MirType::semantic(byte))),
            "runtime-call-atomic" => program.functions[0].locals.push(local(2, atomic)),
            "runtime-call-char" => program.functions[0].locals.push(local(2, char_ty)),
            "runtime-call-suspend" => program.functions[0].locals.push(local(2, promise)),
            "runtime-call-complex" => program.functions[0].locals.push(local(2, complex)),
            "runtime-call-thread" | "runtime-call-scan" => {
                program.functions[0].locals.push(local(2, tensor))
            }
            _ => {}
        }
        if feature == "runtime-call-scan" {
            let mut helper = program.functions[0].clone();
            helper.id = MirFunctionId(1);
            helper.locals.push(local(1, int));
            for id in 0..2 {
                helper.params.push(MirParam {
                    local: MirLocalId(id),
                    name: None,
                    ty: int,
                    mode: MirParamMode::Owned,
                    span: span(),
                });
            }
            program.functions.push(helper);
        }
        let destination = if return_ty == void || feature == "runtime-call-panic-format" {
            None
        } else {
            program.functions[0].locals.push(local(1, return_ty));
            Some(place(1))
        };
        program.functions[0].blocks[0].statements.insert(
            0,
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination,
                    call: MirRuntimeCall {
                        intrinsic,
                        args,
                        return_ty,
                    },
                },
                span: span(),
            },
        );
        check(program, feature, false);
    }
}

#[test]
fn classified_refusals_name_the_construct() {
    let mut types = TypeTable::new();
    let i64ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64)));
    let refuse = |program: MirProgram, feature: &'static str| {
        let interner = Interner::new();
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let mir = ValidatedMir::new(program, ctx).expect("mir");
        let err = lower_program(&mir).expect_err(feature);
        match err {
            LowerError::Unsupported { feature: got, .. } => assert_eq!(got, feature),
            other => panic!("unexpected {other:?}"),
        }
    };
    refuse(
        bin_const(
            i64ty,
            MirBinOp::Coalesce,
            MirConstant::Int(1),
            MirConstant::Int(2),
        ),
        "coalesce",
    );
    let wide = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(129),
    )));
    let interner = Interner::new();
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mir =
        ValidatedMir::new(unary_const(wide, MirUnOp::Neg, MirConstant::Int(1)), ctx).expect("wide");
    let program = lower_program(&mir).expect("signed[129] unary neg lowers to wide-limb LIR");
    assert!(
        program
            .imports
            .iter()
            .any(|imp| imp.name == radix_abi::SYMBOL_WIDE_LIMBS_UNOP),
        "expected wide_limbs_unop import for signed[129] neg"
    );
}

#[test]
fn constant_range_accepts_u8_two_hundred_and_refuses_overflow() {
    let mut types = TypeTable::new();
    let u8ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8)));
    let b8 = MirType::semantic(types.intern(Type::Bits(BitsWidth::B8)));
    let i8ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8)));
    assert_parity(
        &types,
        bin_const(
            u8ty,
            MirBinOp::Add,
            MirConstant::Int(200),
            MirConstant::Int(0),
        ),
    );
    assert_parity(
        &types,
        unary_const(b8, MirUnOp::BitNot, MirConstant::UInt(200)),
    );
    // `MirConstant::UInt(200)` overflows narrow `i8` expected type, so `lower_constant`
    // falls back to `u64` (mirroring `MirConstant::Int`) and the narrowing store traps
    // with `StoreOverflow` rather than failing lowering with an unsupported refusal.
    let neg_200 = unary_const(i8ty, MirUnOp::Neg, MirConstant::UInt(200));
    let interner = Interner::new();
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    if let Ok(mir) = ValidatedMir::new(neg_200, ctx) {
        let lir = lower_program(&mir).expect("u64 fallback lowers out-of-narrow UInt constant");
        let lir = validate(&lir).expect("valid lir");
        let outcome = run(&lir, FuncId(0), &[Scalar::Ptr(0)], &mut NoopHost).expect("oracle");
        assert!(
            matches!(
                outcome,
                Outcome::Trapped {
                    kind: TrapKind::StoreOverflow,
                    ..
                }
            ),
            "expected StoreOverflow trap for -(200u64) -> i8, got {outcome:?}"
        );
    }
}

fn place_neg_program(src_ty: MirType, dst_ty: MirType, input: i64) -> MirProgram {
    MirProgram {
        functions: vec![
            MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![local(0, src_ty), local(1, dst_ty)],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        assign(
                            0,
                            MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(input),
                                )),
                                ty: src_ty,
                                span: span(),
                            },
                        ),
                        MirStatement {
                            kind: MirStatementKind::Call {
                                destination: Some(place(1)),
                                callee: MirCallee::Function(MirFunctionId(1)),
                                args: vec![MirOperand::Place(place(0))],
                            },
                            span: span(),
                        },
                    ],
                    terminator: ret(1),
                    span: span(),
                }],
                return_ty: dst_ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            },
            MirFunction {
                id: MirFunctionId(1),
                source: None,
                name: None,
                params: vec![MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: src_ty,
                    mode: MirParamMode::Owned,
                    span: span(),
                }],
                locals: vec![local(1, dst_ty)],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![assign(
                        1,
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Unary {
                                op: MirUnOp::Neg,
                                operand: MirOperand::Place(place(0)),
                            },
                            ty: dst_ty,
                            span: span(),
                        },
                    )],
                    terminator: ret(1),
                    span: span(),
                }],
                return_ty: dst_ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            },
        ],
    }
}

fn stored_slot_ty(func: &Function, slot: SlotId) -> Ty {
    let mut val_tys: HashMap<ValId, Ty> = HashMap::new();
    let mut slot_addrs: HashMap<ValId, SlotId> = HashMap::new();
    for block in &func.blocks {
        for &(val, ty) in &block.params {
            val_tys.insert(val, ty);
        }
        for inst in &block.insts {
            for &(val, ty) in &inst.results {
                val_tys.insert(val, ty);
            }
            if let Op::StackAddr(s) = inst.op
                && let Some(&(addr, _)) = inst.results.first()
            {
                slot_addrs.insert(addr, s);
            }
        }
    }
    let stored: Vec<Ty> = func
        .blocks
        .iter()
        .flat_map(|block| block.insts.iter())
        .filter_map(|inst| match inst.op {
            Op::Store { addr, val, .. } if slot_addrs.get(&addr) == Some(&slot) => {
                val_tys.get(&val).copied()
            }
            _ => None,
        })
        .collect();
    if stored.len() == 1 {
        return stored[0];
    }
    // After store-to-load forwarding and dead-store elimination, a single-use
    // local slot may be pruned with its value returned directly.
    if stored.is_empty() && !func.slots.iter().any(|s| s.id == slot) {
        let ret_tys: Vec<Ty> = func
            .blocks
            .iter()
            .filter_map(|block| match &block.term {
                Term::Return { vals } if vals.len() == 1 => val_tys.get(&vals[0]).copied(),
                _ => None,
            })
            .collect();
        if let Some(&ty) = ret_tys.first()
            && ret_tys.iter().all(|&t| t == ty)
        {
            return ty;
        }
    }
    assert_eq!(
        stored.len(),
        1,
        "expected exactly one store into {slot:?}, found {stored:?}"
    );
    stored[0]
}

#[test]
fn widening_signed_neg() {
    let mut types = TypeTable::new();
    let i8_ty = int_ty(&mut types, NumericWidth::I8);
    let i16_ty = int_ty(&mut types, NumericWidth::I16);
    let signed9_ty = int_ty(&mut types, NumericWidth::SignedBits(9));

    let check_returned = |src_ty: MirType,
                          dst_ty: MirType,
                          input: i64,
                          expected_scalar: Scalar,
                          expected_carrier: Ty| {
        let program = place_neg_program(src_ty, dst_ty, input);
        let interner = Interner::new();
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let mir = ValidatedMir::new(program, ctx).expect("validated mir");
        let lir = lower_program(&mir).expect("lower");
        if !clif_jit::in_trap_child() {
            let checked = validate(&lir).expect("lir validate");
            assert_eq!(
                stored_slot_ty(&lir.functions[1], SlotId(1)),
                expected_carrier
            );
            let lir_out =
                run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut NoopHost).expect("oracle");
            assert_eq!(lir_out, Outcome::Returned(vec![expected_scalar]));
            let clif_out = clif_jit::eval_value(&mir, &interner, MirFunctionId(0));
            assert!(
                values_match(clif_out, &expected_scalar),
                "clif {clif_out:?} lir {expected_scalar:?}"
            );
        }
        lir
    };

    check_returned(i8_ty, i16_ty, -128, Scalar::I16(128), Ty::I16);
    check_returned(i8_ty, i16_ty, 1, Scalar::I16(-1), Ty::I16);
    let signed9_lir = check_returned(i8_ty, signed9_ty, -128, Scalar::I16(128), Ty::I16);
    let has_signed9_bounds = |bound: i16| {
        signed9_lir.functions[1].blocks.iter().any(|block| {
            block
                .insts
                .iter()
                .any(|inst| matches!(inst.op, Op::Const(Constant::I16(v)) if v == bound))
        })
    };
    assert!(
        has_signed9_bounds(-256),
        "missing signed[9] min range check"
    );
    assert!(has_signed9_bounds(255), "missing signed[9] max range check");

    let overflow_program = place_neg_program(i8_ty, i8_ty, -128);
    let interner = Interner::new();
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mir = ValidatedMir::new(overflow_program, ctx).expect("validated mir");
    let lir = lower_program(&mir).expect("lower");
    let checked = validate(&lir).expect("lir validate");
    assert_eq!(stored_slot_ty(&lir.functions[1], SlotId(1)), Ty::I8);
    let lir_out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut NoopHost).expect("oracle");
    assert!(
        matches!(
            lir_out,
            Outcome::Trapped {
                kind: TrapKind::StoreOverflow,
                ..
            }
        ),
        "{lir_out:?}"
    );
}

fn place_bin_program(
    lhs_ty: MirType,
    rhs_ty: MirType,
    dst_ty: MirType,
    op: MirBinOp,
    lhs_val: MirConstant,
    rhs_val: MirConstant,
) -> MirProgram {
    MirProgram {
        functions: vec![
            MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![local(0, lhs_ty), local(1, rhs_ty), local(2, dst_ty)],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        assign(
                            0,
                            MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Constant(lhs_val)),
                                ty: lhs_ty,
                                span: span(),
                            },
                        ),
                        assign(
                            1,
                            MirValue {
                                id: MirValueId(1),
                                kind: MirValueKind::Operand(MirOperand::Constant(rhs_val)),
                                ty: rhs_ty,
                                span: span(),
                            },
                        ),
                        MirStatement {
                            kind: MirStatementKind::Call {
                                destination: Some(place(2)),
                                callee: MirCallee::Function(MirFunctionId(1)),
                                args: vec![
                                    MirOperand::Place(place(0)),
                                    MirOperand::Place(place(1)),
                                ],
                            },
                            span: span(),
                        },
                    ],
                    terminator: ret(2),
                    span: span(),
                }],
                return_ty: dst_ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            },
            MirFunction {
                id: MirFunctionId(1),
                source: None,
                name: None,
                params: vec![
                    MirParam {
                        local: MirLocalId(0),
                        name: None,
                        ty: lhs_ty,
                        mode: MirParamMode::Owned,
                        span: span(),
                    },
                    MirParam {
                        local: MirLocalId(1),
                        name: None,
                        ty: rhs_ty,
                        mode: MirParamMode::Owned,
                        span: span(),
                    },
                ],
                locals: vec![local(2, dst_ty)],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![assign(
                        2,
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op,
                                lhs: MirOperand::Place(place(0)),
                                rhs: MirOperand::Place(place(1)),
                            },
                            ty: dst_ty,
                            span: span(),
                        },
                    )],
                    terminator: ret(2),
                    span: span(),
                }],
                return_ty: dst_ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            },
        ],
    }
}

#[test]
fn parity_widened_binary_arithmetic() {
    let mut types = TypeTable::new();
    let i32_ty = int_ty(&mut types, NumericWidth::I32);
    let u32_ty = int_ty(&mut types, NumericWidth::U32);
    let i64_ty = int_ty(&mut types, NumericWidth::I64);
    let f32_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32)));
    let f64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F64)));
    let sat_i32_ty = MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::I32)));

    let check = |lhs_ty: MirType,
                 rhs_ty: MirType,
                 dst_ty: MirType,
                 op: MirBinOp,
                 lhs_val: MirConstant,
                 rhs_val: MirConstant,
                 expected: Scalar,
                 expected_carrier: Ty| {
        let program = place_bin_program(lhs_ty, rhs_ty, dst_ty, op, lhs_val, rhs_val);
        let interner = Interner::new();
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        if clif_jit::in_trap_child() {
            return;
        }
        let mir = ValidatedMir::new(program, ctx).expect("validated mir");
        let lir = lower_program(&mir).expect("lower");
        let checked = validate(&lir).expect("lir validate");
        assert_eq!(
            stored_slot_ty(&lir.functions[1], SlotId(2)),
            expected_carrier,
            "destination slot store width mismatch for {op:?}"
        );
        let lir_out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut NoopHost).expect("oracle");
        assert_eq!(lir_out, Outcome::Returned(vec![expected]));
        let clif_out = clif_jit::eval_value(&mir, &interner, MirFunctionId(0));
        assert!(
            values_match(clif_out, &expected),
            "clif {clif_out:?} lir {expected:?}"
        );
    };

    // Exact prior work reproducers: i32 + i32 -> i64 without narrow i32 overflow or 4-byte store.
    check(
        i32_ty,
        i32_ty,
        i64_ty,
        MirBinOp::Add,
        MirConstant::Int(1),
        MirConstant::Int(2),
        Scalar::I64(3),
        Ty::I64,
    );
    check(
        i32_ty,
        i32_ty,
        i64_ty,
        MirBinOp::Add,
        MirConstant::Int(i64::from(i32::MAX)),
        MirConstant::Int(1),
        Scalar::I64(i64::from(i32::MAX) + 1),
        Ty::I64,
    );
    check(
        i32_ty,
        i32_ty,
        i64_ty,
        MirBinOp::Sub,
        MirConstant::Int(i64::from(i32::MIN)),
        MirConstant::Int(1),
        Scalar::I64(i64::from(i32::MIN) - 1),
        Ty::I64,
    );
    check(
        i32_ty,
        i32_ty,
        i64_ty,
        MirBinOp::Mul,
        MirConstant::Int(i64::from(i32::MAX)),
        MirConstant::Int(2),
        Scalar::I64(i64::from(i32::MAX) * 2),
        Ty::I64,
    );
    check(
        i32_ty,
        i32_ty,
        i64_ty,
        MirBinOp::Div,
        MirConstant::Int(i64::from(i32::MIN)),
        MirConstant::Int(-1),
        Scalar::I64(-i64::from(i32::MIN)),
        Ty::I64,
    );
    check(
        u32_ty,
        u32_ty,
        i64_ty,
        MirBinOp::Add,
        MirConstant::UInt(u64::from(u32::MAX)),
        MirConstant::UInt(1),
        Scalar::I64(i64::from(u32::MAX) + 1),
        Ty::I64,
    );
    check(
        f32_ty,
        f32_ty,
        f64_ty,
        MirBinOp::Add,
        MirConstant::Float(1.5),
        MirConstant::Float(2.25),
        Scalar::F64(3.75),
        Ty::F64,
    );

    // Narrowing cases: wider operands must compute at the wider width and enforce
    // destination store policy before truncating (never pre-truncate operands).
    let sat_program = place_bin_program(
        i64_ty,
        i64_ty,
        sat_i32_ty,
        MirBinOp::Add,
        MirConstant::Int(5_000_000_000),
        MirConstant::Int(5_000_000_000),
    );
    let interner = Interner::new();
    let mut sat_ctx = MirValidationContext::new(&types);
    sat_ctx.interner = MirInterner::Borrowed(&interner);
    let sat_mir = ValidatedMir::new(sat_program, sat_ctx).expect("validated mir");
    let sat_lir = lower_program(&sat_mir).expect("lower");
    let sat_checked = validate(&sat_lir).expect("lir validate");
    assert_eq!(stored_slot_ty(&sat_lir.functions[1], SlotId(2)), Ty::I32);
    let sat_out = run(&sat_checked, FuncId(0), &[Scalar::Ptr(0)], &mut NoopHost).expect("oracle");
    assert_eq!(sat_out, Outcome::Returned(vec![Scalar::I32(i32::MAX)]));

    let trap_program = place_bin_program(
        i64_ty,
        i64_ty,
        i32_ty,
        MirBinOp::Add,
        MirConstant::Int(4_294_967_296),
        MirConstant::Int(0),
    );
    let interner = Interner::new();
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mir = ValidatedMir::new(trap_program, ctx).expect("validated mir");
    let lir = lower_program(&mir).expect("lower");
    let checked = validate(&lir).expect("lir validate");
    assert_eq!(stored_slot_ty(&lir.functions[1], SlotId(2)), Ty::I32);
    let lir_out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut NoopHost).expect("oracle");
    assert!(
        matches!(
            lir_out,
            Outcome::Trapped {
                kind: TrapKind::StoreOverflow,
                ..
            }
        ),
        "narrowing i64 -> trapping i32 did not trap StoreOverflow: {lir_out:?}"
    );
}

#[test]
fn parity_widened_small_call_destinations() {
    let mut types = TypeTable::new();
    let narrow = int_ty(&mut types, NumericWidth::I8);
    let wide = MirType::semantic(types.primitive(Primitive::Int));
    for fallible in [false, true] {
        let mut program = place_neg_program(narrow, narrow, 7);
        program.functions[0].locals[1].ty = wide;
        program.functions[0].return_ty = wide;
        if fallible {
            program.functions[1].error_ty = Some(wide);
            let call = program.functions[0].blocks[0].statements.pop().unwrap();
            let MirStatementKind::Call {
                destination,
                callee,
                args,
            } = call.kind
            else {
                unreachable!()
            };
            program.functions[0].blocks[0].terminator.kind = MirTerminatorKind::TryCall {
                destination,
                callee,
                args,
                ok_block: MirBlockId(1),
                error_place: place(1),
                error_block: MirBlockId(2),
            };
            program.functions[0].blocks.push(MirBlock {
                id: MirBlockId(1),
                statements: vec![],
                terminator: ret(1),
                span: span(),
            });
            program.functions[0].blocks.push(MirBlock {
                id: MirBlockId(2),
                statements: vec![],
                terminator: ret(1),
                span: span(),
            });
        }
        assert_parity(&types, program);
    }
}

#[test]
fn parity_widened_call_destinations() {
    let mut types = TypeTable::new();
    let i32_ty = int_ty(&mut types, NumericWidth::I32);
    let i64_ty = int_ty(&mut types, NumericWidth::I64);
    let u32_ty = int_ty(&mut types, NumericWidth::U32);
    let f32_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32)));
    let f64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F64)));
    for (src, dst, value, expected) in [
        (i32_ty, i64_ty, MirConstant::Int(-123), Scalar::I64(-123)),
        (
            u32_ty,
            i64_ty,
            MirConstant::UInt(4_000_000_000),
            Scalar::I64(4_000_000_000),
        ),
        (f32_ty, f64_ty, MirConstant::Float(1.5), Scalar::F64(1.5)),
    ] {
        for fallible in [false, true] {
            let call = MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(place(0)),
                    callee: MirCallee::definition(radix_hir::DefId(2)),
                    args: vec![],
                },
                span: span(),
            };
            let entry = if fallible {
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::TryCall {
                            destination: Some(place(0)),
                            callee: MirCallee::definition(radix_hir::DefId(2)),
                            args: vec![],
                            ok_block: MirBlockId(1),
                            error_place: place(1),
                            error_block: MirBlockId(2),
                        },
                        span: span(),
                    },
                    span: span(),
                }
            } else {
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![call],
                    terminator: ret(0),
                    span: span(),
                }
            };
            let mut blocks = vec![entry];
            if fallible {
                blocks.push(MirBlock {
                    id: MirBlockId(1),
                    statements: vec![],
                    terminator: ret(0),
                    span: span(),
                });
                blocks.push(MirBlock {
                    id: MirBlockId(2),
                    statements: vec![],
                    terminator: ret(1),
                    span: span(),
                });
            }
            let program = MirProgram {
                functions: vec![
                    MirFunction {
                        id: MirFunctionId(0),
                        source: Some(radix_hir::DefId(1)),
                        name: None,
                        params: vec![],
                        locals: vec![local(0, dst), local(1, dst)],
                        temps: vec![],
                        blocks,
                        return_ty: dst,
                        error_ty: None,
                        is_async: false,
                        is_generator: false,
                        is_arena: false,
                        shader_stage: None,
                        span: span(),
                    },
                    MirFunction {
                        id: MirFunctionId(1),
                        source: Some(radix_hir::DefId(2)),
                        name: None,
                        params: vec![],
                        locals: vec![local(0, src)],
                        temps: vec![],
                        blocks: vec![MirBlock {
                            id: MirBlockId(0),
                            statements: vec![assign(
                                0,
                                MirValue {
                                    id: MirValueId(0),
                                    kind: MirValueKind::Operand(MirOperand::Constant(
                                        value.clone(),
                                    )),
                                    ty: src,
                                    span: span(),
                                },
                            )],
                            terminator: ret(0),
                            span: span(),
                        }],
                        return_ty: src,
                        error_ty: fallible.then_some(dst),
                        is_async: false,
                        is_generator: false,
                        is_arena: false,
                        shader_stage: None,
                        span: span(),
                    },
                ],
            };
            let interner = Interner::new();
            let mut ctx = MirValidationContext::new(&types);
            ctx.interner = MirInterner::Borrowed(&interner);
            let mir = ValidatedMir::new(program, ctx).expect("validated mir");
            let clif_out = clif_jit::eval_value(&mir, &interner, MirFunctionId(0));
            let lir = lower_program(&mir).expect("lower");
            let checked = validate(&lir).expect("lir validate");
            assert_eq!(
                stored_slot_ty(&lir.functions[0], SlotId(0)),
                if dst == f64_ty { Ty::F64 } else { Ty::I64 }
            );
            assert_eq!(
                run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut NoopHost).expect("oracle"),
                Outcome::Returned(vec![expected])
            );
            assert!(values_match(clif_out, &expected));
        }
    }
}

#[test]
fn full_width_ranged_i128_wrapping_handles_out_of_range_and_non_finite_floats() {
    use radix_lir::sexp;
    use radix_mir::{MirConversion, MirConversionFlavor, MirIntrinsic, MirRuntimeCall};
    use radix_types::IntPolicy;

    let mut types = TypeTable::new();
    let f64_ty = MirType::semantic(types.primitive(Primitive::Float));
    let full_wrap_i128 = MirType::semantic(types.intern(Type::RangedInt {
        policy: IntPolicy::Wrapping,
        width: NumericWidth::SignedBits(128),
        lo: i128::MIN,
        hi: i128::MAX,
    }));

    let cases = [
        (2.0_f64.powi(127), i128::MIN),
        (-2.0_f64.powi(127), i128::MIN),
        (1.5 * 2.0_f64.powi(127), -(1_i128 << 126)),
        (-1.5 * 2.0_f64.powi(127), 1_i128 << 126),
        (2.0_f64.powi(128), 0_i128),
        (f64::MAX, 0_i128),
        (f64::INFINITY, i128::MAX),
        (f64::NEG_INFINITY, i128::MIN),
        (f64::NAN, 0_i128),
    ];

    for (input, expected) in cases {
        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![local(0, f64_ty), local(1, full_wrap_i128)],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        assign(
                            0,
                            MirValue {
                                id: MirValueId(0),
                                ty: f64_ty,
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Float(input),
                                )),
                                span: span(),
                            },
                        ),
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::local(MirLocalId(1))),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::Convert(MirConversion {
                                        store: None,
                                        flavor: MirConversionFlavor::Runtime,
                                        source_ty: f64_ty,
                                        target_ty: full_wrap_i128,
                                        params: vec![],
                                        recovery: None,
                                        recovery_block: None,
                                        struct_defaults: vec![],
                                    }),
                                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                    return_ty: full_wrap_i128,
                                },
                            },
                            span: span(),
                        },
                    ],
                    terminator: ret(1),
                    span: span(),
                }],
                return_ty: full_wrap_i128,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            }],
        };

        let interner = Interner::new();
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let mir = ValidatedMir::new(program, ctx).expect("validated mir");
        let lir = lower_program(&mir).expect("lower");
        let decoded = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode lir");
        let checked = validate(&decoded).expect("validate decoded lir");
        let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut NoopHost).expect("oracle run");
        assert_eq!(
            out,
            Outcome::Returned(vec![Scalar::I128(expected)]),
            "full-width wrapping i128 failed for {input}"
        );
    }
}

use radix_lir::{Import, TrapKind};
use radix_lir_oracle::{OracleMemory, RuntimeHost};
struct ArenaHost;

impl RuntimeHost for ArenaHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        memory: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        if import.name == radix_abi::SYMBOL_ARENA_ALLOC {
            if args.len() < 2 {
                return Err(TrapKind::ProgramLogic);
            }
            let (Scalar::I64(size), Scalar::I64(align)) =
                (args[args.len() - 2], args[args.len() - 1])
            else {
                return Err(TrapKind::ProgramLogic);
            };
            let sz = usize::try_from(size.max(1)).unwrap_or(1);
            let al = usize::try_from(align.max(1)).unwrap_or(1);
            return Ok(Some(Scalar::Ptr(memory.alloc_bytes(sz, al))));
        }
        if import.name == radix_abi::SYMBOL_CALL_ENTER
            || import.name == radix_abi::SYMBOL_CALL_LEAVE
        {
            return Ok(None);
        }
        Err(TrapKind::ProgramLogic)
    }
}

#[test]
fn capturing_closure_indirect_call_parity() {
    use radix_hir::DefId;
    use radix_mir::{
        MirAggregate, MirAggregateFields, MirAggregateKind, MirCaptureMode, MirClosureCapture,
        MirClosureEnvironment, MirClosureEnvironmentId, MirClosureValue, MirNamedOperand,
        MirPlaceBase, MirProjection, MirTemp, MirTempId,
    };
    use radix_types::{FuncSig, ParamType, Primitive, SemanticParamMode, TypeId};
    fn param(id: u32, ty: MirType) -> MirParam {
        MirParam {
            local: MirLocalId(id),
            name: None,
            ty,
            mode: MirParamMode::Owned,
            span: span(),
        }
    }

    fn temp(id: u32, ty: MirType) -> MirTemp {
        MirTemp {
            id: MirTempId(id),
            ty,
            span: span(),
        }
    }

    fn assign(id: u32, local_id: u32, kind: MirValueKind, ty: MirType) -> MirStatement {
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(local_id)),
                value: MirValue {
                    id: MirValueId(id),
                    kind,
                    ty,
                    span: span(),
                },
            },
            span: span(),
        }
    }

    fn fn_type(
        types: &mut TypeTable,
        params: Vec<TypeId>,
        ret: TypeId,
        err: Option<TypeId>,
        capturing: bool,
    ) -> MirType {
        let id = types.function(FuncSig {
            type_params: vec![],
            params: params
                .into_iter()
                .map(|ty| ParamType {
                    ty,
                    mode: SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                })
                .collect(),
            ret,
            err,
            is_async: false,
            is_generator: false,
            is_capturing: capturing,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        });
        MirType::semantic(id)
    }

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let k_sym = interner.intern("k");
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let unknown = MirType::semantic(types.primitive(Primitive::Unknown));
    let cb_ty = fn_type(
        &mut types,
        vec![int.semantic_id()],
        int.semantic_id(),
        None,
        true,
    );
    let env_id = MirClosureEnvironmentId(0);
    let k_def = DefId(10);

    // Closure body: fn(x: int) -> int { return x + env.k }
    let closure_body = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, int)],
        locals: vec![local(1, cb_ty), local(2, int)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![assign(
                0,
                2,
                MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    rhs: MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(1)),
                        projections: vec![MirProjection::ClosureCapture {
                            environment: env_id,
                            source: k_def,
                        }],
                    }),
                },
                int,
            )],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    // fn make_adder(k: int) -> (int) capture -> int { return fn(x) capture -> int { x + k } }
    let make_adder = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![param(0, int)],
        locals: vec![local(1, cb_ty)],
        temps: vec![temp(0, unknown)],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::temp(MirTempId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::ClosureEnvironment(env_id),
                            ty: unknown,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: k_sym,
                                value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            }]),
                        },
                    },
                    span: span(),
                },
                assign(
                    0,
                    1,
                    MirValueKind::Closure(MirClosureValue {
                        function: MirFunctionId(0),
                        environment: MirOperand::Temp(MirTempId(0)),
                        environment_id: env_id,
                    }),
                    cb_ty,
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: cb_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    // fn apply(cb: (int) capture -> int, x: int) -> int { return cb(x) }
    let apply_fn = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: None,
        params: vec![param(0, cb_ty), param(1, int)],
        locals: vec![local(2, int)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    callee: MirCallee::Value(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                },
                span: span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    // fn main(k: int, x: int) -> int { let f = make_adder(k); return apply(f, x) }
    let main_fn = MirFunction {
        id: MirFunctionId(3),
        source: None,
        name: None,
        params: vec![param(0, int), param(1, int)],
        locals: vec![local(2, cb_ty), local(3, int)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        callee: MirCallee::Function(MirFunctionId(2)),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        ],
                    },
                    span: span(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(3),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    let env = MirClosureEnvironment {
        id: env_id,
        function: MirFunctionId(0),
        value_ty: cb_ty,
        environment_local: MirLocalId(1),
        captures: vec![MirClosureCapture {
            source: k_def,
            name: k_sym,
            ty: int,
            source_place: MirPlace::local(MirLocalId(0)),
            mode: MirCaptureMode::Value,
        }],
    };

    // A zero-argument entry allows both harnesses to execute the same MIR.
    let mut entry = main_fn.clone();
    entry.id = MirFunctionId(4);
    entry.params.clear();
    entry.blocks[0].statements = vec![MirStatement {
        kind: MirStatementKind::Call {
            destination: Some(MirPlace::local(MirLocalId(3))),
            callee: MirCallee::Function(MirFunctionId(3)),
            args: vec![
                MirOperand::Constant(MirConstant::Int(5)),
                MirOperand::Constant(MirConstant::Int(37)),
            ],
        },
        span: span(),
    }];
    let program = MirProgram {
        functions: vec![closure_body, make_adder, apply_fn, main_fn, entry],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.closure_environments.insert(env.id, env);
    let mir = ValidatedMir::new(program, ctx).expect("validated closure MIR");
    let lir = lower_program_with_config(&mir, LowerConfig::canonical()).expect("lower closure");
    let valid = validate(&lir).expect("validate closure LIR");
    let outcome = run(&valid, FuncId(4), &[Scalar::Ptr(0)], &mut ArenaHost).expect("oracle");
    let Outcome::Returned(values) = outcome else {
        panic!("oracle trapped: {outcome:?}")
    };
    assert_eq!(values, vec![Scalar::I64(42)]);
    let clif = clif_jit::eval_value(&mir, &interner, MirFunctionId(4));
    assert!(
        clif_jit::values_match(clif, &values[0]),
        "CLIF {clif:?}, LIR {values:?}"
    );
}
