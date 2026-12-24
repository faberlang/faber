//! Stage-2 libraries pass large records by value, including on every HIR
//! accessor. Preserve value semantics with Arc::make_mut on the first write.
//! Keep the Stage-1 artifact (also embedded for user Rust builds) unchanged.
//! Use syntax spans so diagnostics retain the original generated line numbers.
use syn::visit::{self, Visit};

pub fn prepare(source: String, target: &str) -> String {
    let file = syn::parse_file(&source).expect("parse generated library");
    let mut pass = Records {
        wasm: target == "wasm",
        module: String::new(),
        owner: None,
        edits: Vec::new(),
    };
    pass.visit_file(&file);
    pass.edits.sort_by_key(|(at, _)| *at);
    let mut result = String::with_capacity(source.len());
    let mut cursor = 0;
    for (at, text) in pass.edits {
        result.push_str(&source[cursor..at]);
        result.push_str(&text);
        cursor = at;
    }
    result.push_str(&source[cursor..]);
    result
}

struct Records {
    wasm: bool,
    module: String,
    owner: Option<String>,
    edits: Vec<(usize, String)>,
}

impl Records {
    fn shared(&self, module: &str, name: &str) -> bool {
        (module, name) == ("sexp", "Tree")
            || self.wasm
                && matches!(
                    (module, name),
                    ("units", "UnitInfo")
                        | ("emit_state", "FnDecl")
                        | ("module_builder", "WasmModule")
                )
    }

    fn record(&self, path: &syn::Path) -> Option<String> {
        let mut parts = path.segments.iter().map(|s| s.ident.to_string());
        let (module, name) = match (parts.next()?, parts.next(), parts.next(), parts.next()) {
            (name, None, None, None) if name == "Self" => return self.owner.clone(),
            (name, None, None, None) => (self.module.clone(), name),
            (root, Some(module), Some(name), None) if root == "crate" => (module, name),
            _ => return None,
        };
        self.shared(&module, &name).then_some(name)
    }
}

impl<'ast> Visit<'ast> for Records {
    fn visit_item_mod(&mut self, item: &'ast syn::ItemMod) {
        let old = std::mem::replace(&mut self.module, item.ident.to_string());
        visit::visit_item_mod(self, item);
        self.module = old;
    }

    fn visit_item_impl(&mut self, item: &'ast syn::ItemImpl) {
        let old = self.owner.take();
        if let syn::Type::Path(ty) = &*item.self_ty {
            self.owner = self.record(&ty.path);
        }
        visit::visit_item_impl(self, item);
        self.owner = old;
    }

    fn visit_item_struct(&mut self, item: &'ast syn::ItemStruct) {
        let name = item.ident.to_string();
        if !self.shared(&self.module, &name) {
            return;
        }
        let syn::Fields::Named(fields) = &item.fields else {
            panic!("expected named record")
        };
        self.edits
            .push((item.ident.span().byte_range().end, "Data".into()));
        let eq = if item.attrs.iter().any(|attr| {
            attr.path().is_ident("derive")
                && attr
                    .parse_args_with(
                        syn::punctuated::Punctuated::<syn::Path, syn::Token![,]>::parse_terminated,
                    )
                    .is_ok_and(|paths| paths.iter().any(|p| p.is_ident("PartialEq")))
        }) {
            ", PartialEq"
        } else {
            ""
        };
        self.edits.push((fields.brace_token.span.close().byte_range().end, format!(
            " #[derive(Clone{eq})] pub struct {name}(pub std::sync::Arc<{name}Data>); \
             impl std::ops::Deref for {name} {{ type Target = {name}Data; fn deref(&self) -> &Self::Target {{ &self.0 }} }} \
             impl std::ops::DerefMut for {name} {{ fn deref_mut(&mut self) -> &mut Self::Target {{ std::sync::Arc::make_mut(&mut self.0) }} }}"
        )));
    }

    fn visit_expr_struct(&mut self, expr: &'ast syn::ExprStruct) {
        if let Some(name) = self.record(&expr.path) {
            let path = &expr.path;
            let mut data = path
                .segments
                .iter()
                .map(|s| s.ident.to_string())
                .collect::<Vec<_>>();
            *data.last_mut().unwrap() = format!("{name}Data");
            let end = path.segments.last().unwrap().ident.span().byte_range().end;
            self.edits
                .push((end, format!("(std::sync::Arc::new({}", data.join("::"))));
            self.edits
                .push((expr.brace_token.span.close().byte_range().end, "))".into()));
        }
        visit::visit_expr_struct(self, expr);
    }
}
