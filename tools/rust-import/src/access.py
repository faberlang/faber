"""Lower checked range pipelines and slice matches to guards + a Faber failure channel."""

import json
import string

from context_import import Context, guard, mb, ret, unwrap_block
from engine_import import invoke, named
from lower import at, binding, binop, call, node, tag, var


def throw(x):
    return ["throw", x]


class Access(Context):
    def expr(self, x, env):
        k, *a = node(x)

        def rec(x):
            return self.expr(x, env)

        if k == "macro" and a[0] == "format":
            lit, *more = a[1]
            if not (lit[0] == "lit"):
                raise ValueError("unsupported Rust shape, expected lit[0] == 'lit'")
            fmt = json.loads('"' + lit[1] + '"')
            parts = []
            args = []
            for text, key, spec, conv in string.Formatter().parse(fmt):
                parts.append(text)
                if key is None:
                    continue
                if not (not spec and (not conv)):
                    raise ValueError(
                        "unsupported Rust shape, expected not spec and (not conv)"
                    )
                parts.append("§")
                if key:
                    args.append(env[key])
                else:
                    comma, ident, dot, method, group = more
                    if not (
                        comma == ["punct", "Comma"]
                        and dot == ["punct", "Dot"]
                        and (method == ["name", "len"])
                        and (group == ["group", "Parenthesis", []])
                    ):
                        raise ValueError(
                            "unsupported Rust shape, expected comma == ['punct', 'Comma'] and dot == ['punct', 'Dot'] and (method == ['name', 'len']) and (group == ['group', 'Parenthesis', []])"
                        )
                    args.append(call(env[ident[1]], "length"))
            lit = ["lit", "".join(parts)]
            return invoke(lit, *args) if args else lit
        if k == "block":
            return rec(unwrap_block(x))
        if k == "if":
            (s,) = a[1]
            return ["cond", rec(a[0]), rec(node(s)[1]), rec(a[2])]
        if k == "method" and a[1] == "to_vec":
            self.resolve(x, "std::slice::", "to_vec")
            n = self.temp("snapshot")
            self.out.append(var(n, rec(a[0]), ["copy", ["list", "u8"]]))
            return n
        if k == "method" and a[1] == "len":
            self.resolve(x, ("core::slice", "std::vec::Vec"), "len")
            return call(rec(a[0]), "length")
        return super().expr(x, env)

    def read_pattern(self, p, env):
        if not (p[:2] == ["variant", "Some"]):
            raise ValueError(
                "unsupported Rust shape, expected p[:2] == ['variant', 'Some']"
            )
        (case,) = p[2]
        cat, tagname, fields = case
        union, variant = tagname.split("::")
        if not (union == "Binding"):
            raise ValueError("unsupported Rust shape, expected union == 'Binding'")
        keys = [field[0] for field in self.layouts[variant]]
        aliases = (
            dict(fields) if cat == "struct" else dict(zip(keys, fields, strict=True))
        )
        if not (aliases.keys() <= set(keys)):
            raise ValueError(
                "unsupported Rust shape, expected aliases.keys() <= set(keys)"
            )
        bind = []
        for key in keys:
            if key not in aliases:
                bind.append("?")
                continue
            raw = aliases[key][1]
            name = self.temp(raw)
            env[raw] = name
            bind.append(name)
        return [variant, bind]

    def checked(self, x, env, unused=False):
        # Option::ok_or_else is the error policy of this checked-add chain.
        check, op, closures = node(x)[1:]
        if not (op == "ok_or_else"):
            raise ValueError("unsupported Rust shape, expected op == 'ok_or_else'")
        self.resolve(x, "std::option::Option", op)
        err = throw(self.expr(node(closures[0])[2], env))
        ops = []
        while node(check)[2] != "checked_add":
            _, base, what, fs = node(check)
            if what not in ("and_then", "filter", "map"):
                raise ValueError(
                    "unsupported Rust shape, expected what in ('and_then', 'filter', 'map')"
                )
            self.resolve(check, "std::option::Option", what)
            ops.append((what, node(fs[0])))
            check = base
        self.resolve(check, "core::num::<impl usize>", "checked_add")
        _, left, _, args = node(check)
        lhs = self.expr(left, env)
        rhs = self.expr(args[0], env)
        if tag(args[0]) == "method" and node(args[0])[2] == "len":
            n = self.temp("length")
            self.out.append(var(n, rhs, "u64"))
            rhs = n
        self.out.append(guard(binop("Gt", lhs, binop("Sub", "MAX_INDEX", rhs)), err))
        value = binop("Add", lhs, rhs)
        if ops and ops[-1][0] != "map":
            n = self.temp("limit")
            self.out.append(var(n, value, "u64"))
            value = n
        for op, closure in reversed(ops):
            _, pats, body = closure
            scope = env.copy()
            if pats[0][0] == "bind":
                scope[pats[0][1]] = value
            if op == "filter":
                test = self.expr(body, scope)
                if test[0:2] == ["bin", "LtEq"]:
                    test = ["bin", "Gt", *test[2:]]
                else:
                    test = ["not", test]
                self.out.append(guard(test, err))
            if op == "map":
                value = self.expr(body, scope)
            if op == "and_then":
                source, m, idx = node(body)[1:]
                if not (m == "get" and tag(idx[0]) == "range"):
                    raise ValueError(
                        "unsupported Rust shape, expected m == 'get' and tag(idx[0]) == 'range'"
                    )
                self.resolve(body, "core::slice::", "get")
                data = self.expr(source, scope)
                lo, hi = [self.expr(v, scope) for v in node(idx[0])[1:]]
                if not (lo == lhs and hi == value):
                    raise ValueError(
                        "unsupported Rust shape, expected lo == lhs and hi == value"
                    )
                self.out.append(guard(binop("Gt", hi, call(data, "length")), err))
                value = at(data, ["range", lo, hi])
        return value

    def result_expr(self, x, env):
        if tag(x) == "call":
            _, n = node(node(x)[1])
            (val,) = node(x)[2]
            if n == "Err":
                self.out.append(throw(self.expr(val, env)))
                return
            if n == "Ok":
                if node(val) == ["tuple", []]:
                    return
                value = self.expr(val, env)
                if self.result == ["list", "u8"]:
                    self.out.append(var("snapshot", value, ["copy", self.result]))
                    value = "snapshot"
                self.out.append(ret(value))
                return
        self.out.append(ret(self.checked(x, env)))

    def dispatch(self, source, arms, default):
        # All get calls return an optional element. Never project through an absent value.
        self.out.extend(
            [
                var("item", source),
                guard(binop("Eq", "item", None), *default),
                ["match", "item", arms, default],
            ]
        )

    def handle(self, body, env):
        first = node(body[0])
        x = first[1]
        if first[0] == "value" and tag(x) == "match":
            _, getter, branches = node(x)
            arms = []
            default = None
            for p, cond, rhs in branches:
                if cond:
                    raise ValueError("guarded result")
                scope = env.copy()
                self.out = []
                if p[0] == "_":
                    self.result_expr(rhs, scope)
                    default = self.out
                else:
                    h = self.read_pattern(p, scope)
                    self.result_expr(rhs, scope)
                    arms.append(h + [self.out])
            if not (default):
                raise ValueError("unsupported Rust shape, expected default")
            self.out = []
            self.dispatch(self.expr(getter, env), arms, default)
        elif first[0] == "value" and tag(x) == "macro":
            # matches!(owner.field.get(index), Some(Enum::Variant { .. }))
            _, mac, tokens = node(x)
            if not (mac == "matches"):
                raise ValueError("unsupported Rust shape, expected mac == 'matches'")
            a, dot, b, dot2, m, params, comma, some, variant = tokens
            if not (
                dot == dot2 == ["punct", "Dot"]
                and m == ["name", "get"]
                and (some == ["name", "Some"])
            ):
                raise ValueError(
                    "unsupported Rust shape, expected dot == dot2 == ['punct', 'Dot'] and m == ['name', 'get'] and (some == ['name', 'Some'])"
                )
            if not (variant[2][-1] == ["group", "Brace", [["punct", "DotDot"]]]):
                raise ValueError(
                    "unsupported Rust shape, expected variant[2][-1] == ['group', 'Brace', [['punct', 'DotDot']]]"
                )
            name = variant[2][2][1]
            src = mb(env[a[1]], b[1])
            get = call(src, "get", env[params[2][0][1]])
            self.dispatch(
                get,
                [[name, ["?"] * len(self.layouts[name]), [ret(True)]]],
                [ret(False)],
            )
        elif first[0] == "let-else":
            _, pat, _, getter, alternative = first
            (s,) = alternative
            err = node(node(s)[1])[1]
            if not (node(node(err)[1]) == ["path", "Err"]):
                raise ValueError(
                    "unsupported Rust shape, expected node(node(err)[1]) == ['path', 'Err']"
                )
            failure = throw(self.expr(node(err)[2][0], env))
            scope = env.copy()
            h = self.read_pattern(pat, scope)
            self.out = []
            for st in body[1:]:
                k, *a = node(st)
                if k == "semi" and tag(a[0]) == "try":
                    self.checked(node(a[0])[1], scope)
                elif k == "let" and tag(a[2]) == "try":
                    n = self.temp(binding(a[0]))
                    value = self.checked(node(a[2])[1], scope)
                    scope[a[0][1]] = n
                    self.out.append(var(n, value, "u64"))
                elif k == "value":
                    self.result_expr(a[0], scope)
                else:
                    self.statement(st, scope, False)
            success = self.out
            self.out = []
            self.dispatch(self.expr(getter, env), [h + [success]], [failure])
        else:
            raise ValueError(first)

    def function(self, owner, item):
        if not owner or node(item)[1] not in (
            "buffer",
            "buffer_len",
            "bytes",
            "write",
            "is_direct",
        ):
            return super().function(owner, item)
        self.owner = owner
        self.used = set()
        self.out = []
        self.closures = {}
        self.is_accumulator = False
        _, n, params, out, body, _ = node(item)
        args = []
        env = {}
        for p, t in params:
            key = p[1]
            if key == "self":
                name = "ctx"
                typ = [t[0], owner]
            else:
                name = key
                typ = self.ty(t)
                if t[0] == "ref":
                    typ = ["ref", typ]
            env[key] = name
            self.used.add(name)
            args.append([name, typ])
        if named(out) == "Result":
            self.result = self.ty(out[2][0])
            err = "string"
        elif named(out) == "KernelResult":
            self.result = "void"
            err = "string"
        else:
            self.result = self.ty(out)
            err = None
        self.handle(body, env)
        return [
            "fn",
            "queue_write" if n == "write" else n,
            args,
            self.result,
            self.out,
            err,
        ]

    def full(self):
        return [var("MAX_INDEX", 2**64 - 1, "u64", "const"), *self.build(True, True)]
