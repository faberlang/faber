//! Sync-generator frame storage and yield suspension emission.
//!
//! A frame is scoped to one generator definition. Locals and resumable range temporaries use the
//! same field path whether they are source bindings or emitter-owned values, so re-entering a
//! resume function preserves control-flow state across yields.

use crate::Emitter;
use crate::error::{not_yet, unsupported};
use crate::items::Returns;
use crate::ty::Ty;
use radix_codegen_shared::CodegenError;
use radix_hir::HirExpression;

/// Collected C frame members and resume labels for one sync generator.
pub(crate) struct GeneratorFrame {
    /// C typedef name, derived from the function symbol.
    pub(crate) struct_name: String,
    /// Mutable C field declarations (source mutability is enforced by HIR checks).
    pub(crate) fields: Vec<String>,
    /// Next continuation label; zero is the initial entry state.
    pub(crate) next_state: u32,
    /// Parameter stores performed by the initializer after zeroing the frame.
    pub(crate) initializers: Vec<String>,
}

impl Emitter<'_> {
    /// Declare a local or resumable temporary, recording a struct member in frame mode.
    ///
    /// Outside a generator this preserves ordinary block-local declarations. In a generator the
    /// returned expression addresses persistent frame storage; callers must assign it rather than
    /// place it in a declaration.
    pub(crate) fn hold(
        &mut self,
        ty: Ty,
        name: &str,
        mutable: bool,
    ) -> Result<String, CodegenError> {
        let declaration = self.declare(ty, name, true)?;
        if let Some(frame) = &mut self.frame {
            frame.fields.push(format!("    {declaration};\n"));
            Ok(format!("faber_g->{name}"))
        } else {
            self.declare(ty, name, mutable)
        }
    }

    /// Hold an emitter temporary whose C carrier is wider than any source `Ty`.
    pub(crate) fn hold_c_type(&mut self, c_type: &str, name: &str) -> String {
        if let Some(frame) = &mut self.frame {
            frame.fields.push(format!("    {c_type} {name};\n"));
            format!("faber_g->{name}")
        } else {
            format!("{c_type} {name}")
        }
    }

    /// Emit a generator yield as a settled output store and a numbered resume case.
    pub(crate) fn yield_statement(
        &mut self,
        out: &mut String,
        value: &HirExpression,
    ) -> Result<(), CodegenError> {
        let Returns::Generator(class) = self.returns else {
            return Err(not_yet("yield outside a generator frame"));
        };
        let value = self.expr(value)?;
        let settled = self.settle(value, class)?;
        if settled.value != crate::expr::Value::from(class) {
            return Err(unsupported("yield value stored without a store check"));
        }
        let frame = self
            .frame
            .as_mut()
            .ok_or_else(|| unsupported("generator yield without an active frame"))?;
        let state = frame.next_state;
        frame.next_state += 1;
        self.line(out, &format!("faber_g->state = {state};"));
        self.line(out, &format!("*faber_out = {};", settled.text));
        self.line(out, "return 1;");
        self.depth -= 1;
        self.line(out, &format!("case {state}:;"));
        self.depth += 1;
        Ok(())
    }
}
