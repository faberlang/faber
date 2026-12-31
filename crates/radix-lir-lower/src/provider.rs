//! Lowering for `MirIntrinsic::Provider`: CLI entry/dispatch/argv and direct Norma I/O routes.
//!
//! In linked packages, Norma `.fab` bodies lower to `sermo` channel calls backed by `faber-leaf`.
//! Single-file MIR and host-entry lowering retain `MirIntrinsic::Provider` for:
//! - `KernelModule::Process` CLI dispatch (`cli:dispatch`) and checked entry/subcommand records
//!   (`cli:entry-record`, `cli:subcommand-record`), matching `runtime/clif/src/cli_entry.rs`.
//! - `KernelModule::Process` captured argv (`argv`), matching `__faber_clif_v1_entry_args`.
//! - Direct `norma:*` / `KernelModule::*` operations backed 1:1 by `faber-leaf` routes via the
//!   explicit arena-threaded `faber-rt-v1` provider facade.
//!
//! Pure-Faber or unrecognized provider calls refuse explicitly by route name rather than
//! silently falling back.

use crate::aggregate::{LoweredValue, ResolvedPlace};
use crate::layout::{
    AggregateLayoutKind, HandleKind, PhysicalLayout, ValueRepr, classify_repr_with_channels,
};
use crate::{BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarPolicy, refuse};
use radix_lir::{
    Block, BlockHint, CmpOp, Constant, ConvertOp, Inst, MemFlags, Op, Term, Ty, ValId,
};
use radix_mir_core::{
    KernelModule, MirConstant, MirOperand, MirPlace, MirProvider, MirProviderKind, MirType,
};
use radix_runtime_contract::clif_cli::{
    DISPATCH_PROVIDER, RECORD_PROVIDER, SUBCOMMAND_RECORD_PROVIDER,
};

/// Resolved direct `faber-leaf` route mapping for a `MirIntrinsic::Provider` call.
struct LeafRoute {
    route: String,
    append_newline: bool,
}

#[derive(Clone, Copy)]
enum LeafFamily {
    Console,
    Fs,
    Process,
    Time,
    Random,
    Net,
    Http,
    Db,
}

impl LeafFamily {
    const fn route_prefix(self) -> &'static str {
        match self {
            Self::Console => "consolum",
            Self::Fs => radix_lexer::KeywordId::Solum.canonical_key(),
            Self::Process => "processus",
            Self::Time => "tempus",
            Self::Random => "aleator",
            Self::Net => "caelum",
            Self::Http => "http",
            Self::Db => "db",
        }
    }
}

enum PackageModule<'a> {
    Stdlib(&'a str),
    Bare(&'a str),
}

fn classify_package_module(module: &str) -> Option<PackageModule<'_>> {
    if let Some(suffix) = module
        .strip_prefix("norma:")
        .or_else(|| module.strip_prefix("faber:"))
    {
        return Some(PackageModule::Stdlib(suffix));
    }
    if module.contains(':') {
        return None;
    }
    Some(PackageModule::Bare(module))
}

fn resolve_stdlib_family(suffix: &str) -> Option<LeafFamily> {
    match suffix {
        "console" => Some(LeafFamily::Console),
        "fs" => Some(LeafFamily::Fs),
        "process" => Some(LeafFamily::Process),
        "random" => Some(LeafFamily::Random),
        "time" => Some(LeafFamily::Time),
        "net" => Some(LeafFamily::Net),
        "http" | "http/client" | "http/server" => Some(LeafFamily::Http),
        "db" => Some(LeafFamily::Db),
        _ => None,
    }
}

fn resolve_leaf_family(
    provider: &MirProvider,
    interner: &radix_lexer::Interner,
) -> Option<LeafFamily> {
    match provider.kind {
        MirProviderKind::Kernel(KernelModule::Console) => Some(LeafFamily::Console),
        MirProviderKind::Kernel(KernelModule::Filesystem) => Some(LeafFamily::Fs),
        MirProviderKind::Kernel(KernelModule::Process) => Some(LeafFamily::Process),
        MirProviderKind::Kernel(KernelModule::Random) => Some(LeafFamily::Random),
        MirProviderKind::Kernel(_) => None,
        MirProviderKind::Package => {
            let mod_head = provider
                .module
                .first()
                .map(|sym| interner.resolve(*sym))
                .unwrap_or("");
            match classify_package_module(mod_head)? {
                PackageModule::Stdlib(suffix) => resolve_stdlib_family(suffix),
                PackageModule::Bare(name) => {
                    let fs_latin = radix_lexer::KeywordId::Solum.canonical_key();
                    match name {
                        "consolum" => Some(LeafFamily::Console),
                        head if head == fs_latin => Some(LeafFamily::Fs),
                        "processus" => Some(LeafFamily::Process),
                        "aleator" => Some(LeafFamily::Random),
                        "tempus" => Some(LeafFamily::Time),
                        "caelum" => Some(LeafFamily::Net),
                        "http/client" | "http/server" => None,
                        other => resolve_stdlib_family(other),
                    }
                }
            }
        }
    }
}

/// Map a `MirProvider` (module path + operation name) to its canonical `faber-leaf` route.
fn resolve_leaf_route(
    provider: &MirProvider,
    interner: &radix_lexer::Interner,
) -> Option<LeafRoute> {
    let op = interner.resolve(provider.name);
    let family = resolve_leaf_family(provider, interner)?;
    let (verb, append_newline) = match (family, op) {
        // Console (`native/norma/src/console.fab`)
        (LeafFamily::Console, "print" | "write_line") => ("dic", true),
        (LeafFamily::Console, "write_line_async") => ("dicet", true),
        (LeafFamily::Console, "write_partial") => ("dic", false),
        (LeafFamily::Console, "write_partial_async") => ("dicet", false),
        (LeafFamily::Console, "warn_line" | "debug_line") => ("mone", true),
        (LeafFamily::Console, "warn_line_async" | "debug_line_async") => ("monet", true),
        (LeafFamily::Console, "read_line") => ("lege", false),
        (LeafFamily::Console, "read_line_async") => ("leget", false),
        (LeafFamily::Console, "read_bytes") => ("hauri", false),
        (LeafFamily::Console, "read_bytes_async") => ("hauriet", false),
        (LeafFamily::Console, "write_bytes" | "write_bytes_async") => ("funde", false),
        (LeafFamily::Console, "input_ended") => ("desinit", false),
        (LeafFamily::Console, "stdin_is_tty") => ("audit", false),
        (LeafFamily::Console, "stdout_is_tty") => ("loquitur", false),
        (LeafFamily::Console, "stderr_is_tty") => ("admonet", false),
        (LeafFamily::Console, "tty_size") => ("metire", false),
        (LeafFamily::Console, "tty_raw") => ("raw", false),
        (LeafFamily::Console, "tty_key") => ("key", false),
        // Filesystem (`native/norma/src/fs.fab`)
        (LeafFamily::Fs, "read_file" | "read_file_async") => ("lege", false),
        (LeafFamily::Fs, "read_bytes") => ("hauri", false),
        (LeafFamily::Fs, "read_bytes_async") => ("hauriet", false),
        (LeafFamily::Fs, "read_range") => ("partem", false),
        (LeafFamily::Fs, "find") => ("inveni", false),
        (LeafFamily::Fs, "read_lines") => ("carpe", false),
        (LeafFamily::Fs, "read_lines_async") => ("carpiet", false),
        (LeafFamily::Fs, "write_file") => ("scribe", false),
        (LeafFamily::Fs, "write_file_async") => ("scribet", false),
        (LeafFamily::Fs, "write_bytes" | "write_bytes_async") => ("funde", false),
        (LeafFamily::Fs, "write_file_durably" | "write_bytes_durably") => ("conde", false),
        (LeafFamily::Fs, "append") => ("appone", false),
        (LeafFamily::Fs, "append_bytes" | "append_async") => ("apponet", false),
        (LeafFamily::Fs, "exists") => ("exstat", false),
        (LeafFamily::Fs, "exists_async") => ("exstabit", false),
        (LeafFamily::Fs, "is_directory") => ("directoriumne", false),
        (LeafFamily::Fs, "is_regular") => ("regularene", false),
        (LeafFamily::Fs, "is_readable") => ("legibilene", false),
        (LeafFamily::Fs, "is_symlink") => ("vinculumne", false),
        (LeafFamily::Fs, "byte_length") => ("mensura", false),
        (LeafFamily::Fs, "mode") => ("modus", false),
        (LeafFamily::Fs, "stat") => ("status", false),
        (LeafFamily::Fs, "stat_async") => ("status_async", false),
        (LeafFamily::Fs, "read_link") => ("sequere", false),
        (LeafFamily::Fs, "read_link_async") => ("sequetur", false),
        (LeafFamily::Fs, "create_link") => ("vincula", false),
        (LeafFamily::Fs, "delete") => ("dele", false),
        (LeafFamily::Fs, "delete_async") => ("delet", false),
        (LeafFamily::Fs, "copy") => ("copy", false),
        (LeafFamily::Fs, "copy_async") => ("copy_async", false),
        (LeafFamily::Fs, "rename") => ("renomina", false),
        (LeafFamily::Fs, "rename_async") => ("renominabit", false),
        (LeafFamily::Fs, "touch") => ("tange", false),
        (LeafFamily::Fs, "touch_async") => ("tanget", false),
        (LeafFamily::Fs, "set_mode") => ("modum", false),
        (LeafFamily::Fs, "create_dir") => ("crea", false),
        (LeafFamily::Fs, "create_dir_async") => ("creabit", false),
        (LeafFamily::Fs, "list_dir") => ("enumera", false),
        (LeafFamily::Fs, "list_dir_async") => ("enumerabit", false),
        (LeafFamily::Fs, "remove_tree") => ("amputa", false),
        (LeafFamily::Fs, "remove_tree_async") => ("amputabit", false),
        (LeafFamily::Fs, "join") => ("iunge", false),
        (LeafFamily::Fs, "parent") => ("parens", false),
        (LeafFamily::Fs, "file_name") => ("nomen", false),
        (LeafFamily::Fs, "extension") => ("suffixum", false),
        (LeafFamily::Fs, "resolve") => ("absolve", false),
        (LeafFamily::Fs, "home") => ("domus", false),
        (LeafFamily::Fs, "temp_dir") => ("temporarium", false),
        (LeafFamily::Fs, "create_temp_dir") => ("crea_temporarium", false),
        (LeafFamily::Fs, "digest_file") => ("digere", false),
        // Process (`native/norma/src/process.fab`)
        (LeafFamily::Process, "argv") => ("argumenta", false),
        (LeafFamily::Process, "script_path") => ("scriptum", false),
        (LeafFamily::Process, "exec") => ("exsequi", false),
        (LeafFamily::Process, "exec_async") => ("exsequetur", false),
        (LeafFamily::Process, "read_env") => ("lege", false),
        (LeafFamily::Process, "cwd") => ("sedes", false),
        (LeafFamily::Process, "chdir") => ("muta", false),
        (LeafFamily::Process, "pid") => ("identitas", false),
        (LeafFamily::Process, "spawn" | "spawn_with") => ("genera", false),
        (LeafFamily::Process, "wait") => ("exspecta", false),
        (LeafFamily::Process, "kill") => ("neca", false),
        (LeafFamily::Process, "detach") => ("dimitte", false),
        (LeafFamily::Process, "capture" | "capture_with") => ("captura", false),
        (LeafFamily::Process, "exit_process") => ("exi", false),
        // Time (`native/norma/src/time.fab`)
        (LeafFamily::Time, "now") => ("nunc", false),
        (LeafFamily::Time, "monotonic") => ("monotonicum", false),
        (LeafFamily::Time, "active") => ("activum", false),
        (LeafFamily::Time, "sleep" | "sleep_async") => ("dormiet", false),
        // Random (`native/norma/src/random.fab`)
        (LeafFamily::Random, "random_float") => ("fractum", false),
        (LeafFamily::Random, "random_int") => ("sortire", false),
        (LeafFamily::Random, "random_bytes") => ("octetos", false),
        (LeafFamily::Random, "uuid") => ("uuid", false),
        (LeafFamily::Random, "seed") => ("semina", false),
        // Net (`native/norma/src/net.fab`)
        (LeafFamily::Net, "listen") => ("ausculta", false),
        (LeafFamily::Net, "listen_async") => ("auscultabit", false),
        (LeafFamily::Net, "connect") => ("necte", false),
        (LeafFamily::Net, "connect_async") => ("nectet", false),
        // Http (`native/norma/src/http/client.fab`, `native/norma/src/http/server.fab`)
        (LeafFamily::Http, "agent") => ("agent", false),
        (LeafFamily::Http, "get") => ("get", false),
        (LeafFamily::Http, "delete") => ("delete", false),
        (LeafFamily::Http, "post") => ("post", false),
        (LeafFamily::Http, "put") => ("put", false),
        (LeafFamily::Http, "patch") => ("patch", false),
        (LeafFamily::Http, "request") => ("request", false),
        (LeafFamily::Http, "request_open") => ("request_open", false),
        (LeafFamily::Http, "read") => ("read", false),
        (LeafFamily::Http, "request_send") => ("request_send", false),
        (LeafFamily::Http, "request_head") => ("request_head", false),
        (LeafFamily::Http, "listen") => ("listen", false),
        (LeafFamily::Http, "listen_tls") => ("listen_tls", false),
        (LeafFamily::Http, "accept") => ("accept", false),
        (LeafFamily::Http, "respond") => ("respond", false),
        (LeafFamily::Http, "respond_open") => ("respond_open", false),
        (LeafFamily::Http, "respond_chunk") => ("respond_chunk", false),
        (LeafFamily::Http, "respond_finish") => ("respond_finish", false),
        (LeafFamily::Http, "stop") => ("stop", false),
        (LeafFamily::Http, "port") => ("port", false),
        // Database (`native/norma/src/db.fab`)
        (LeafFamily::Db, "execute") => ("execute", false),
        (LeafFamily::Db, "next") => ("next", false),
        (LeafFamily::Db, "commit") => ("commit", false),
        (LeafFamily::Db, "rollback") => ("rollback", false),
        (LeafFamily::Db, "prepared_execute") => ("prepared_execute", false),
        (LeafFamily::Db, "prepared_returning_id") => ("prepared_returning_id", false),
        _ => return None,
    };
    Some(LeafRoute {
        route: format!("{}:{verb}", family.route_prefix()),
        append_newline,
    })
}

fn format_provider_route(provider: &MirProvider, interner: &radix_lexer::Interner) -> String {
    let mut parts: Vec<&str> = provider
        .module
        .iter()
        .map(|sym| interner.resolve(*sym))
        .collect();
    parts.push(interner.resolve(provider.name));
    let route = parts.join("::");
    match provider.kind {
        MirProviderKind::Package => format!("package:{route}"),
        MirProviderKind::Kernel(module) => format!("kernel:{}:{route}", module.name()),
    }
}

impl FnLowerer<'_> {
    /// Lower `MirIntrinsic::Provider` for CLI entry shims, `processus::argv`, and direct
    /// `faber-leaf`-backed Norma routes.
    pub(crate) fn lower_provider(
        &mut self,
        destination: &Option<MirPlace>,
        provider: &MirProvider,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some(interner) = self.interner else {
            return Err(refuse("runtime-call-provider", &self.name));
        };
        let op_name = interner.resolve(provider.name);

        if provider.kind == MirProviderKind::Kernel(KernelModule::Process) {
            if provider.module.is_empty() && op_name == DISPATCH_PROVIDER {
                return self.lower_cli_dispatch(destination, args, cursor, completed);
            }
            if provider.module.is_empty()
                && matches!(op_name, RECORD_PROVIDER | SUBCOMMAND_RECORD_PROVIDER)
            {
                let subcommand = op_name == SUBCOMMAND_RECORD_PROVIDER;
                return self.lower_cli_record(destination, args, subcommand, cursor, completed);
            }
            if op_name == "argv" {
                return self.lower_entry_args(destination, args, cursor, completed);
            }
        }

        if let Some(leaf) = resolve_leaf_route(provider, interner) {
            return self.lower_leaf_provider_call(
                destination,
                &leaf,
                args,
                return_ty,
                cursor,
                completed,
            );
        }

        Err(LowerError::Unsupported {
            feature: "runtime-call-provider",
            context: format!(
                "{} in {}",
                format_provider_route(provider, interner),
                self.name
            ),
        })
    }

    fn emit_descriptor_slice(
        &mut self,
        args: &[MirOperand],
        insts: &mut Vec<Inst>,
    ) -> Result<(ValId, ValId), LowerError> {
        let Some(interner) = self.interner else {
            return Err(refuse("runtime-call-provider", &self.name));
        };
        let [MirOperand::Constant(MirConstant::String(descriptor))] = args else {
            return Err(refuse("runtime-call-provider", &self.name));
        };
        let text = interner.resolve(*descriptor);
        let len_i64 =
            i64::try_from(text.len()).map_err(|_| refuse("runtime-call-provider", &self.name))?;
        let data_id = self.data.intern_raw_utf8(text);
        let ptr = self.emit_data_addr(insts, data_id);
        let len = self.emit_const(insts, Constant::I64(len_i64));
        Ok((ptr, len))
    }

    fn lower_cli_dispatch(
        &mut self,
        destination: &Option<MirPlace>,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some(dst_place) = destination else {
            return Err(refuse("runtime-call-provider", &self.name));
        };
        let (ptr, len) = self.emit_descriptor_slice(args, &mut cursor.insts)?;
        let imp = self.imports.cli_dispatch();
        let index = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, len], Ty::I64);
        let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
        self.write_resolved_place(
            dst,
            LoweredValue::Scalar(
                index,
                ScalarInfo {
                    ty: Ty::I64,
                    policy: ScalarPolicy::TrappingSigned,
                    bit_width: 64,
                },
            ),
            cursor,
            completed,
        )
    }

    fn lower_entry_args(
        &mut self,
        destination: &Option<MirPlace>,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        if !args.is_empty() {
            return Err(refuse("runtime-call-provider", &self.name));
        }
        let Some(dst_place) = destination else {
            return Err(refuse("runtime-call-provider", &self.name));
        };
        let imp = self.imports.arguments();
        let handle = self.call_rt_import_val(&mut cursor.insts, imp, &[], Ty::Ptr);
        let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
        self.write_resolved_place(
            dst,
            LoweredValue::RuntimeArray {
                handle,
                info: crate::layout::RuntimeArrayInfo::from_elem(ValueRepr::Handle(
                    HandleKind::Text,
                )),
            },
            cursor,
            completed,
        )
    }

    fn lower_cli_record(
        &mut self,
        destination: &Option<MirPlace>,
        args: &[MirOperand],
        subcommand: bool,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some(dst_place) = destination else {
            return Err(refuse("runtime-call-provider", &self.name));
        };
        let (desc_ptr, desc_len) = self.emit_descriptor_slice(args, &mut cursor.insts)?;
        let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
        let ResolvedPlace::Physical {
            addr: dst_addr,
            layout,
            ..
        } = dst
        else {
            return Err(refuse("runtime-call-provider", &self.name));
        };
        let AggregateLayoutKind::Record(fields) = layout.kind else {
            return Err(refuse("runtime-call-provider", &self.name));
        };
        let imp = if subcommand {
            self.imports.cli_subcommand_record()
        } else {
            self.imports.cli_entry_record()
        };
        let record_ptr =
            self.call_rt_import_val(&mut cursor.insts, imp, &[desc_ptr, desc_len], Ty::Ptr);

        // `cli_entry::record` and `classify_record` both sort slots lexically by field name,
        // so the field index matches the runtime record slot directly.
        for (slot_idx, field) in fields.iter().enumerate() {
            let slot_i64 =
                i64::try_from(slot_idx).map_err(|_| refuse("runtime-call-provider", &self.name))?;
            let slot_val = self.emit_const(&mut cursor.insts, Constant::I64(slot_i64));
            let field_addr = self.emit_ptr_offset(&mut cursor.insts, dst_addr, field.offset);
            self.unpack_cli_record_field(
                record_ptr,
                slot_val,
                field_addr,
                &field.repr,
                cursor,
                completed,
            )?;
        }
        Ok(())
    }

    fn unpack_cli_record_field(
        &mut self,
        record_ptr: ValId,
        slot_val: ValId,
        field_addr: ValId,
        repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match repr {
            ValueRepr::Handle(HandleKind::Text) => {
                let imp = self.imports.cli_record_field_bits();
                let bits = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[record_ptr, slot_val],
                    Ty::I64,
                );
                let ptr = self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, bits, Ty::Ptr);
                self.store_ptr(cursor, field_addr, ptr);
                Ok(())
            }
            ValueRepr::Handle(HandleKind::Bytes) => {
                let imp = self.imports.cli_record_field_bytes();
                let ptr = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[record_ptr, slot_val],
                    Ty::Ptr,
                );
                self.store_ptr(cursor, field_addr, ptr);
                Ok(())
            }
            ValueRepr::RuntimeArray(arr_info) => {
                let kind_i32 = i32::try_from(arr_info.value_kind).unwrap_or(0);
                let kind_val = self.emit_const(&mut cursor.insts, Constant::I32(kind_i32));
                let imp = self.imports.cli_record_field_array();
                let ptr = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[record_ptr, slot_val, kind_val],
                    Ty::Ptr,
                );
                self.store_ptr(cursor, field_addr, ptr);
                Ok(())
            }
            ValueRepr::Scalar(info) => {
                let imp = self.imports.cli_record_field_bits();
                let bits = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[record_ptr, slot_val],
                    Ty::I64,
                );
                self.store_cli_scalar_bits(bits, *info, field_addr, cursor, completed);
                Ok(())
            }
            ValueRepr::Physical(PhysicalLayout {
                kind:
                    AggregateLayoutKind::Option {
                        payload,
                        payload_offset,
                        ..
                    },
                ..
            }) => self.unpack_cli_option_field(
                record_ptr,
                slot_val,
                field_addr,
                payload,
                *payload_offset,
                cursor,
                completed,
            ),
            _ => Err(refuse("runtime-call-provider", &self.name)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn unpack_cli_option_field(
        &mut self,
        record_ptr: ValId,
        slot_val: ValId,
        field_addr: ValId,
        payload: &ValueRepr,
        payload_offset: u32,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let opt_tag_imp = self.imports.cli_record_field_opt_tag();
        let opt_tag = self.call_rt_import_val(
            &mut cursor.insts,
            opt_tag_imp,
            &[record_ptr, slot_val],
            Ty::I32,
        );
        let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
        let is_present = self.emit_cmp(&mut cursor.insts, CmpOp::SGe, opt_tag, zero);

        let present_bb = self.alloc_block();
        let absent_bb = self.alloc_block();
        let merge_bb = self.alloc_block();
        let cur_insts = std::mem::take(&mut cursor.insts);
        let cur_params = std::mem::take(&mut cursor.cur_bb_params);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: cur_params,
            insts: cur_insts,
            term: Term::Branch {
                cond: is_present,
                then_bb: present_bb,
                then_args: vec![],
                else_bb: absent_bb,
                else_args: vec![],
            },
        });

        // Present arm: tag byte = 1, decode inner payload into `payload_offset`.
        cursor.cur_bb_id = present_bb;
        cursor.cur_bb_params = vec![];
        cursor.insts = vec![];
        let one_byte = self.emit_const(&mut cursor.insts, Constant::I8(1));
        self.store_val(cursor, field_addr, 0, one_byte);
        let payload_addr = self.emit_ptr_offset(&mut cursor.insts, field_addr, payload_offset);
        match payload {
            ValueRepr::Handle(HandleKind::Text) => {
                let imp = self.imports.cli_record_field_opt_bits();
                let bits = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[record_ptr, slot_val],
                    Ty::I64,
                );
                let ptr = self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, bits, Ty::Ptr);
                self.store_ptr(cursor, payload_addr, ptr);
            }
            ValueRepr::Handle(HandleKind::Bytes) => {
                let imp = self.imports.cli_record_field_bytes();
                let ptr = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[record_ptr, slot_val],
                    Ty::Ptr,
                );
                self.store_ptr(cursor, payload_addr, ptr);
            }
            ValueRepr::RuntimeArray(arr_info) => {
                let kind_i32 = i32::try_from(arr_info.value_kind).unwrap_or(0);
                let kind_val = self.emit_const(&mut cursor.insts, Constant::I32(kind_i32));
                let imp = self.imports.cli_record_field_array();
                let ptr = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[record_ptr, slot_val, kind_val],
                    Ty::Ptr,
                );
                self.store_ptr(cursor, payload_addr, ptr);
            }
            ValueRepr::Scalar(info) => {
                let imp = self.imports.cli_record_field_opt_bits();
                let bits = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[record_ptr, slot_val],
                    Ty::I64,
                );
                self.store_cli_scalar_bits(bits, *info, payload_addr, cursor, completed);
            }
            _ => return Err(refuse("runtime-call-provider", &self.name)),
        }
        let present_insts = std::mem::take(&mut cursor.insts);
        let present_params = std::mem::take(&mut cursor.cur_bb_params);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: present_params,
            insts: present_insts,
            term: Term::Jump {
                target: merge_bb,
                args: vec![],
            },
        });

        // Absent arm: tag byte = 0.
        cursor.cur_bb_id = absent_bb;
        cursor.cur_bb_params = vec![];
        cursor.insts = vec![];
        let zero_byte = self.emit_const(&mut cursor.insts, Constant::I8(0));
        self.store_val(cursor, field_addr, 0, zero_byte);
        let absent_insts = std::mem::take(&mut cursor.insts);
        let absent_params = std::mem::take(&mut cursor.cur_bb_params);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: absent_params,
            insts: absent_insts,
            term: Term::Jump {
                target: merge_bb,
                args: vec![],
            },
        });

        cursor.cur_bb_id = merge_bb;
        cursor.cur_bb_params = vec![];
        cursor.insts = vec![];
        Ok(())
    }

    fn store_cli_scalar_bits(
        &mut self,
        bits: ValId,
        info: ScalarInfo,
        addr: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) {
        let (val, src_info) = match info.policy {
            ScalarPolicy::Float => {
                let f64_val =
                    self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, bits, Ty::F64);
                (
                    f64_val,
                    ScalarInfo {
                        ty: Ty::F64,
                        policy: ScalarPolicy::Float,
                        bit_width: 64,
                    },
                )
            }
            ScalarPolicy::Bool => {
                let b = self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, bits, Ty::I8);
                (
                    b,
                    ScalarInfo {
                        ty: Ty::I8,
                        policy: ScalarPolicy::Bool,
                        bit_width: 8,
                    },
                )
            }
            _ => (
                bits,
                ScalarInfo {
                    ty: Ty::I64,
                    policy: ScalarPolicy::TrappingSigned,
                    bit_width: 64,
                },
            ),
        };
        let converted = self.finish_scalar_to_dst(cursor, completed, val, src_info, info);
        self.store_val(cursor, addr, 0, converted);
    }

    fn store_ptr(&self, cursor: &mut BlockCursor, addr: ValId, ptr: ValId) {
        self.store_val(cursor, addr, 0, ptr);
    }

    fn store_val(&self, cursor: &mut BlockCursor, addr: ValId, offset: i32, val: ValId) {
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr,
                offset,
                val,
                flags: MemFlags::natural(),
            },
        });
    }

    fn lower_leaf_provider_call(
        &mut self,
        destination: &Option<MirPlace>,
        leaf: &LeafRoute,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let route_data = self.data.intern_text(&leaf.route);
        let route_ptr = self.emit_data_addr(&mut cursor.insts, route_data);

        let mut args_arr = self.emit_array_new(&mut cursor.insts, radix_abi::VALUE_KIND_VALOR);
        for (idx, arg) in args.iter().enumerate() {
            let mut lowered = self.lower_typed_operand(arg, cursor, completed, None)?;
            if leaf.append_newline
                && idx == 0
                && let LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Text,
                } = lowered
            {
                let nl_data = self.data.intern_text("\n");
                let nl_ptr = self.emit_data_addr(&mut cursor.insts, nl_data);
                let concat = self.imports.text_concat();
                let joined =
                    self.call_rt_import_val(&mut cursor.insts, concat, &[ptr, nl_ptr], Ty::Ptr);
                lowered = LoweredValue::Handle {
                    ptr: joined,
                    kind: HandleKind::Text,
                };
            }
            let boxed = self.box_to_value_typed(lowered, None, cursor, completed, 0)?;
            let encoded = self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, boxed, Ty::I64);
            args_arr = self.emit_array_push(&mut cursor.insts, args_arr, encoded);
        }

        let dst_repr =
            classify_repr_with_channels(self.mir_ctx, return_ty, &self.name, self.channel_handles)?;
        let result = match &dst_repr {
            ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never => {
                let imp = self.imports.provider_call();
                self.call_rt_import_val(&mut cursor.insts, imp, &[route_ptr, args_arr], Ty::Ptr);
                LoweredValue::Void
            }
            ValueRepr::Handle(HandleKind::Text) => {
                let empty = self.data.intern_text("");
                let fallback = self.emit_data_addr(&mut cursor.insts, empty);
                let imp = self.imports.provider_call_text_or();
                let ptr = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[route_ptr, args_arr, fallback],
                    Ty::Ptr,
                );
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Text,
                }
            }
            ValueRepr::Handle(HandleKind::Value) => {
                let imp = self.imports.provider_call();
                let ptr = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[route_ptr, args_arr],
                    Ty::Ptr,
                );
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Value,
                }
            }
            ValueRepr::Scalar(info) => match info.policy {
                ScalarPolicy::Bool => {
                    let fb = self.emit_const(&mut cursor.insts, Constant::I8(0));
                    let imp = self.imports.provider_call_i1_or();
                    let val = self.call_rt_import_val(
                        &mut cursor.insts,
                        imp,
                        &[route_ptr, args_arr, fb],
                        Ty::I8,
                    );
                    LoweredValue::Scalar(val, *info)
                }
                ScalarPolicy::Float => {
                    let fb = self.emit_const(&mut cursor.insts, Constant::F64(0.0));
                    let imp = self.imports.provider_call_f64_or();
                    let raw = self.call_rt_import_val(
                        &mut cursor.insts,
                        imp,
                        &[route_ptr, args_arr, fb],
                        Ty::F64,
                    );
                    let f64_info = ScalarInfo {
                        ty: Ty::F64,
                        policy: ScalarPolicy::Float,
                        bit_width: 64,
                    };
                    let val = self.finish_scalar_to_dst(cursor, completed, raw, f64_info, *info);
                    LoweredValue::Scalar(val, *info)
                }
                _ => {
                    let fb = self.emit_const(&mut cursor.insts, Constant::I64(0));
                    let imp = self.imports.provider_call_i64_or();
                    let raw = self.call_rt_import_val(
                        &mut cursor.insts,
                        imp,
                        &[route_ptr, args_arr, fb],
                        Ty::I64,
                    );
                    let i64_info = ScalarInfo {
                        ty: Ty::I64,
                        policy: ScalarPolicy::TrappingSigned,
                        bit_width: 64,
                    };
                    let val = self.finish_scalar_to_dst(cursor, completed, raw, i64_info, *info);
                    LoweredValue::Scalar(val, *info)
                }
            },
            _ => return Err(refuse("runtime-call-provider", &self.name)),
        };

        if let Some(dst_place) = destination {
            let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
            self.write_resolved_place(dst, result, cursor, completed)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "provider_test.rs"]
mod tests;
