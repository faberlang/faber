//! Snapshot objects reachable from static aggregate inputs before executing a body.

use crate::Emitter;
use crate::error::unsupported;
use crate::genus::{Field, Shape};
use crate::ty::{Elem, Inner, Ty};
use radix_codegen_shared::CodegenError;
use std::fmt::Write as _;

impl Emitter<'_> {
    /// Name a graph visitor for a pointer-bearing input, if it has one.
    fn borrow_visitor(&self, ty: Ty) -> Result<Option<(Ty, String)>, CodegenError> {
        let ty = match ty {
            Ty::Opt(Inner::Class(id)) => Ty::Class(id),
            Ty::Opt(Inner::List(elem)) => Ty::List(elem),
            ty => ty,
        };
        let name = match ty {
            Ty::Class(id) => {
                let genus = self.genus(id)?;
                if matches!(&genus.shape, Shape::Enum { variants } if variants.iter().all(|v| v.fields.is_empty()))
                {
                    return Ok(None);
                }
                format!("faber_borrow_{}", genus.c_name)
            }
            Ty::Record(id) => format!("faber_borrow_record_{id}"),
            Ty::List(elem) => format!("faber_borrow_list_{}", self.elem_suffix(elem)?),
            _ => return Ok(None),
        };
        Ok(Some((ty, name)))
    }

    pub(crate) fn borrow_visit_call(
        &self,
        ty: Ty,
        value: &str,
        out: &str,
        count: &str,
        capacity: &str,
    ) -> Result<Option<String>, CodegenError> {
        Ok(self
            .borrow_visitor(ty)?
            .map(|(_, name)| format!("{name}({value}, {out}, {count}, {capacity})")))
    }

    /// Generate visitors that snapshot each identity once across all input paths.
    /// A growing heap array avoids both exponential path counts and a graph-sized VLA;
    /// the caller owns it with a cleanup attribute covering every return path.
    pub(crate) fn borrow_declarations(&self) -> Result<String, CodegenError> {
        let mut pending = Vec::new();
        for function in self.functions.values().filter(|f| f.sret.is_some()) {
            if let Some(id) = function.receiver.map(|id| function.instance.unwrap_or(id)) {
                pending.push(Ty::Class(id));
            }
            pending.extend(function.params.iter().copied());
        }
        let mut visitors = Vec::new();
        while let Some(ty) = pending.pop() {
            let Some((ty, name)) = self.borrow_visitor(ty)? else {
                continue;
            };
            if visitors.iter().any(|(existing, _)| *existing == ty) {
                continue;
            }
            visitors.push((ty, name));
            match ty {
                Ty::Class(id) => {
                    let genus = self.genus(id)?;
                    match &genus.shape {
                        Shape::Class => pending.extend(genus.fields.iter().map(|f| f.ty)),
                        Shape::Enum { variants } => pending
                            .extend(variants.iter().flat_map(|v| v.fields.iter().map(|f| f.ty))),
                    }
                }
                Ty::Record(id) => pending.extend(self.structural_fields(id)?.iter().map(|f| f.ty)),
                Ty::List(Elem::Class(id)) => pending.push(Ty::Class(id)),
                Ty::List(Elem::Nested(packed)) => {
                    if let Some(elem) = Elem::unpack(packed) {
                        pending.push(Ty::List(elem));
                    }
                }
                _ => {}
            }
        }
        if visitors.is_empty() && !self.uses_borrow_free {
            return Ok(String::new());
        }
        visitors.sort_by(|a, b| a.1.cmp(&b.1));
        let mut out = String::from(
            "static inline __attribute__((unused)) void faber_borrow_free(const void ***items) { free((void *)*items); }\n",
        );
        for (ty, name) in &visitors {
            writeln!(out, "static inline void {name}({} src, const void ***out, size_t *count, size_t *capacity);", self.c_type(*ty)?).ok();
        }
        for (ty, name) in &visitors {
            writeln!(out, "static inline void {name}({} src, const void ***out, size_t *count, size_t *capacity) {{", self.c_type(*ty)?).ok();
            if !matches!(ty, Ty::Record(_)) {
                out.push_str("    if (!src) return;\n    for (size_t i = 0; i < *count; ++i) if ((*out)[i] == src) return;\n    if (*count == *capacity) {\n        if (*capacity > SIZE_MAX / 2 / sizeof(**out)) abort();\n        size_t next = *capacity ? *capacity * 2 : 16;\n        const void **items = realloc((void *)*out, next * sizeof(**out));\n        if (!items) abort();\n        *out = items; *capacity = next;\n    }\n    (*out)[(*count)++] = src;\n");
            }
            match *ty {
                Ty::Class(id) => {
                    let genus = self.genus(id)?;
                    let fields: Vec<(Option<i64>, &Field)> = match &genus.shape {
                        Shape::Class => genus.fields.iter().map(|f| (None, f)).collect(),
                        Shape::Enum { variants } => variants
                            .iter()
                            .flat_map(|v| v.fields.iter().map(move |f| (Some(v.tag), f)))
                            .collect(),
                    };
                    for (tag, field) in fields {
                        if let Some(call) = self.borrow_visit_call(
                            field.ty,
                            &format!("src->{}", field.c_name),
                            "out",
                            "count",
                            "capacity",
                        )? {
                            if let Some(tag) = tag {
                                writeln!(out, "    if (src->tag == {tag}) {call};").ok();
                            } else {
                                writeln!(out, "    {call};").ok();
                            }
                        }
                    }
                }
                Ty::Record(id) => {
                    for field in self.structural_fields(id)? {
                        if let Some(call) = self.borrow_visit_call(
                            field.ty,
                            &format!("src.{}", field.c_name),
                            "out",
                            "count",
                            "capacity",
                        )? {
                            writeln!(out, "    {call};").ok();
                        }
                    }
                }
                Ty::List(elem) => {
                    let inner = match elem {
                        Elem::Class(id) => Some(Ty::Class(id)),
                        Elem::Nested(p) => Elem::unpack(p).map(Ty::List),
                        _ => None,
                    };
                    if let Some(inner) = inner
                        && let Some(call) = self.borrow_visit_call(
                            inner,
                            "src->items[i]",
                            "out",
                            "count",
                            "capacity",
                        )?
                    {
                        writeln!(out, "    for (int64_t i = 0; i < src->len; ++i) {call};").ok();
                    }
                }
                _ => return Err(unsupported("non-aggregate borrow visitor")),
            }
            out.push_str("    (void)src; (void)out; (void)count; (void)capacity;\n}\n");
        }
        Ok(out)
    }
}
