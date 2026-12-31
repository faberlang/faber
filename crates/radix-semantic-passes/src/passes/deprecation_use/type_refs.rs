//! AST type-reference traversal for `@ faber deprecated` type, interface, and schema uses.

use radix_syntax::{
    ClassMemberKind, ContractRefExpr, ElseClause, GenericArgExpr, IfBody, IfStmt, Program, Stmt,
    StmtKind, TypeExpr, TypeExprKind,
};

use super::DeprecationUseChecker;

impl DeprecationUseChecker<'_> {
    pub(super) fn walk_program_type_refs(&mut self, program: &Program) {
        for stmt in &program.statements {
            self.walk_stmt_types(stmt);
        }
    }

    fn walk_stmt_types(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::Var(decl) => {
                if let Some(ty) = &decl.ty {
                    self.walk_type_expr(ty);
                }
            }
            StmtKind::Func(decl) => {
                for param in &decl.type_params {
                    for bound in &param.bounds {
                        self.check_contract_ref(bound);
                    }
                    if let Some(radix_syntax::GenericParamDefault::Type(ty)) = &param.default {
                        self.walk_type_expr(ty);
                    }
                }
                for param in &decl.params {
                    self.walk_type_expr(&param.ty);
                }
                if let Some(ret) = &decl.ret {
                    self.walk_type_expr(ret);
                }
                if let Some(body) = &decl.body {
                    for inner in &body.statements {
                        self.walk_stmt_types(inner);
                    }
                }
            }
            StmtKind::Class(decl) => {
                for contract in &decl.implements {
                    self.check_contract_ref(contract);
                }
                for member in &decl.members {
                    match &member.kind {
                        ClassMemberKind::Field(field) => self.walk_type_expr(&field.ty),
                        // A const size supply has no authored type; its
                        // initializer is a compile-time fact, checked where
                        // field defaults are checked.
                        ClassMemberKind::ConstSize { .. } => {}
                        ClassMemberKind::Method(method) => {
                            for param in &method.params {
                                self.walk_type_expr(&param.ty);
                            }
                            if let Some(ret) = &method.ret {
                                self.walk_type_expr(ret);
                            }
                            if let Some(body) = &method.body {
                                for inner in &body.statements {
                                    self.walk_stmt_types(inner);
                                }
                            }
                        }
                    }
                }
            }
            StmtKind::Interface(decl) => {
                for method in &decl.methods {
                    for param in &method.params {
                        self.walk_type_expr(&param.ty);
                    }
                    if let Some(ret) = &method.ret {
                        self.walk_type_expr(ret);
                    }
                }
            }
            StmtKind::TypeAlias(decl) => {
                self.walk_type_expr(&decl.ty);
            }
            StmtKind::Schema(decl) => {
                for col in &decl.columns {
                    self.walk_type_expr(&col.ty);
                }
            }
            StmtKind::Space(decl) => {
                if let Some(derived) = &decl.derived {
                    self.walk_space_expr(derived);
                }
                for axis in &decl.axes {
                    self.walk_type_expr(&axis.ty);
                }
                for method in &decl.methods {
                    self.walk_type_expr(&method.ret);
                }
            }
            StmtKind::Union(decl) => {
                for shared in &decl.shared_fields {
                    self.walk_type_expr(&shared.field.ty);
                }
                for variant in &decl.variants {
                    for field in &variant.fields {
                        self.walk_type_expr(&field.ty);
                    }
                }
            }
            StmtKind::Block(block) => {
                for inner in &block.statements {
                    self.walk_stmt_types(inner);
                }
            }
            StmtKind::If(si) => self.walk_if_stmt_types(si),
            StmtKind::For(itera) => self.walk_if_body_types(&itera.body),
            StmtKind::Do(fac) => {
                for inner in &fac.body.statements {
                    self.walk_stmt_types(inner);
                }
                if let Some(catch) = &fac.catch {
                    for inner in &catch.body.statements {
                        self.walk_stmt_types(inner);
                    }
                }
            }
            StmtKind::Switch(elige) => {
                for arm in &elige.cases {
                    self.walk_if_body_types(&arm.body);
                }
                if let Some(default) = &elige.default {
                    self.walk_if_body_types(&default.body);
                }
            }
            StmtKind::Match(discerne) => {
                for arm in &discerne.arms {
                    self.walk_if_body_types(&arm.body);
                }
                if let Some(default) = &discerne.default {
                    self.walk_if_body_types(&default.body);
                }
            }
            StmtKind::Guard(custodi) => {
                for clause in &custodi.clauses {
                    self.walk_if_body_types(&clause.body);
                }
            }
            StmtKind::Entry(entry) => self.walk_if_body_types(&entry.body),
            StmtKind::Test(test) => {
                for inner in &test.body.statements {
                    self.walk_stmt_types(inner);
                }
            }
            _ => {}
        }
    }

    fn walk_if_body_types(&mut self, body: &IfBody) {
        match body {
            IfBody::Block(block) => {
                for inner in &block.statements {
                    self.walk_stmt_types(inner);
                }
            }
            IfBody::Then(stmt) => self.walk_stmt_types(stmt),
        }
    }

    fn walk_if_stmt_types(&mut self, si: &IfStmt) {
        self.walk_if_body_types(&si.then);
        if let Some(else_clause) = &si.else_ {
            match else_clause {
                ElseClause::ElseIf { stmt, .. } => self.walk_if_stmt_types(stmt),
                ElseClause::Block { body, .. } => {
                    for inner in &body.statements {
                        self.walk_stmt_types(inner);
                    }
                }
                ElseClause::Stmt { stmt, .. } => self.walk_stmt_types(stmt),
            }
        }
    }

    fn check_contract_ref(&mut self, contract: &ContractRefExpr) {
        if let Some(def_id) = self
            .resolver
            .lookup_type(contract.name.name)
            .or_else(|| self.resolver.lookup(contract.name.name))
        {
            self.check_def_id(def_id, contract.name.span);
        }
        for arg in &contract.args {
            self.walk_type_expr(arg);
        }
    }

    fn walk_type_expr(&mut self, ty: &TypeExpr) {
        match &ty.kind {
            TypeExprKind::Named(ident, args) => {
                if let Some(def_id) = self
                    .resolver
                    .lookup_type(ident.name)
                    .or_else(|| self.resolver.lookup(ident.name))
                {
                    self.check_def_id(def_id, ident.span);
                }
                for arg in args {
                    if let GenericArgExpr::Type(inner) = arg {
                        self.walk_type_expr(inner);
                    }
                }
            }
            TypeExprKind::Qualified(path, args) => {
                if path.len() >= 2 {
                    let ns = path[0].name;
                    let member = path[1].name;
                    if let Some(dep) = self.resolver.imported_api_deprecation(ns, member).cloned() {
                        let label = format!(
                            "{}.{}",
                            self.interner.resolve(ns),
                            self.interner.resolve(member)
                        );
                        self.emit("type", &label, &dep, ty.span);
                    }
                }
                for arg in args {
                    if let GenericArgExpr::Type(inner) = arg {
                        self.walk_type_expr(inner);
                    }
                }
            }
            TypeExprKind::Tensor(elem, _)
            | TypeExprKind::Sparse(elem, _)
            | TypeExprKind::Vector(elem, _)
            | TypeExprKind::Matrix(elem, _)
            | TypeExprKind::Atomic(elem) => self.walk_type_expr(elem),
            TypeExprKind::AsyncCursor(item, alternate) => {
                self.walk_type_expr(item);
                if let Some(alternate) = alternate {
                    self.walk_type_expr(alternate);
                }
            }
            TypeExprKind::PromiseFailable(ok, err) => {
                self.walk_type_expr(ok);
                self.walk_type_expr(err);
            }
            TypeExprKind::Func(func) => {
                for param in &func.params {
                    self.walk_type_expr(param);
                }
                self.walk_type_expr(&func.ret);
                if let Some(err) = &func.err {
                    self.walk_type_expr(err);
                }
            }
            TypeExprKind::Union(members) | TypeExprKind::Intersection(members) => {
                for member in members {
                    self.walk_type_expr(member);
                }
            }
            TypeExprKind::Point(space) => self.walk_space_expr(space),
            TypeExprKind::Field {
                domain, element, ..
            } => {
                self.walk_space_expr(domain);
                self.walk_type_expr(element);
            }
            TypeExprKind::Infer
            | TypeExprKind::UnionHole
            | TypeExprKind::FieldListHole
            | TypeExprKind::ParamInt { .. }
            | TypeExprKind::ParamBits { .. }
            | TypeExprKind::ParamWords { .. }
            | TypeExprKind::ParamPages { .. }
            | TypeExprKind::ParamFloat { .. }
            | TypeExprKind::ParamDecimal { .. } => {}
        }
    }

    fn walk_space_expr(&mut self, space: &radix_syntax::SpaceExpr) {
        match &space.kind {
            radix_syntax::SpaceExprKind::Named(_) => {}
            radix_syntax::SpaceExprKind::Paren(inner) => self.walk_space_expr(inner),
            radix_syntax::SpaceExprKind::Apply { base, .. } => self.walk_space_expr(base),
            radix_syntax::SpaceExprKind::Binder { domain, body, .. } => {
                self.walk_space_expr(domain);
                self.walk_space_expr(body);
            }
            radix_syntax::SpaceExprKind::Specialize { base, args } => {
                self.walk_space_expr(base);
                for arg in args {
                    if let GenericArgExpr::Type(inner) = arg {
                        self.walk_type_expr(inner);
                    }
                }
            }
            radix_syntax::SpaceExprKind::Refine { base, .. } => self.walk_space_expr(base),
            radix_syntax::SpaceExprKind::Mapping {
                domain: left,
                codomain: right,
            }
            | radix_syntax::SpaceExprKind::Binary { left, right, .. }
            | radix_syntax::SpaceExprKind::Relation { left, right } => {
                self.walk_space_expr(left);
                self.walk_space_expr(right);
            }
        }
    }
}
