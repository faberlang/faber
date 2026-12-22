from engine_import import Engine, invoke, named, obj
from lower import at, binding, binop, call, node, nullcheck, tag, var


def setval(a, b):
    return ["set", a, b]


def ret(a):
    return ["return", a]


def guard(a, *body):
    return ["if", a, list(body)]


def mb(a, n):
    return ["member", a, n]


def unwrap_block(x):
    if tag(x) == "block":
        (s,) = node(x)[1]
        if not (tag(s) == "value"):
            raise ValueError("unsupported Rust shape, expected tag(s) == 'value'")
        return node(s)[1]
    return x


class Context(Engine):
    def fields(self, name):
        mutable = {
            "CpuChunkObservation": "*",
            "LaunchContext": [
                "window",
                "writes",
                "stopped",
                "fault_facts",
                "cpu_observation",
            ],
            "ClosureEngine": "*",
        }
        which = mutable.get(name, [])
        return [
            [n, self.ty(t), "mut" if which == "*" or n in which else "let"]
            for n, t in self.records[name]
        ]

    def default(self, n):
        def zero(t):
            if t == "u64":
                return 0
            if t == "bool":
                return False
            if t[0] == "union":
                return None
            if t[0] in ("list", "map"):
                return ["empty"]
            raise ValueError(t)

        return obj(n, [[k, zero(t)] for k, t, _ in self.fields(n)])

    def expr(self, x, env):
        k, *a = node(x)

        def rec(x):
            return self.expr(x, env)

        if k == "array":
            return ["array", [rec(q) for q in a[0]]]
        if k == "struct" and a[0] == "Self":
            return obj(self.owner, [[key, rec(v)] for key, v in a[1]])
        if k == "unary" and a[0] == "Deref":
            return rec(a[1])
        if k == "paren":
            return ["paren", rec(a[0])]
        if k == "method":
            recv, m, args = a
            if m in (
                "clone",
                "as_deref",
                "into",
                "to_owned",
                "len",
                "get",
                "window",
                "is_direct",
            ):
                if m == "len":
                    self.resolve(x, ("core::slice", "std::vec::Vec"), m)
                    return call(rec(recv), "length")
                if m == "get":
                    self.resolve(x, ("core::slice", "std::collections::BTreeMap"), m)
                    return call(rec(recv), "get", rec(args[0]))
                if m in ("window", "is_direct"):
                    self.resolve(x, "engine::LaunchContext", m)
                    return invoke(m, rec(recv), *map(rec, args))
                self.resolve(
                    x,
                    {
                        "clone": "std::clone::Clone",
                        "as_deref": "std::option::Option",
                        "into": "std::convert::Into",
                        "to_owned": "std::borrow::ToOwned",
                    }[m],
                    m,
                )
                return rec(recv)
            if m == "unwrap_or_default" and self.t[tuple(x["at"])] == "u64":
                self.resolve(x, "std::option::Option", m)
                return binop("Coalesce", rec(recv), 0)
            if m == "cloned":
                self.resolve(x, "std::option::Option", m)
                return rec(recv)
            if m == "ok" and tag(recv) == "call":
                _, callee, vals = node(recv)
                if (
                    node(callee) == ["path", "usize::try_from"]
                    and self.t[tuple(vals[0]["at"])] == "u32"
                ):
                    self.resolve(x, "std::result::Result", "ok")
                    self.resolve(callee, "std::convert::TryFrom", "try_from")
                    self.out.append(
                        var(self.temp("candidate_index"), rec(vals[0]), "u64")
                    )
                    return self.out[-1][2]
        if k == "call":
            _, n = node(a[0])
            args = a[1]
            if n == "Some" and self.t.get(tuple(x["at"]), "").startswith(
                "std::option::Option"
            ):
                return rec(args[0])
            if n.endswith("::default"):
                self.resolve(a[0], "std::default::Default", "default")
                return self.default(
                    self.owner if n.startswith("Self::") else n.split("::")[0]
                )
            if n == "Arc::new":
                self.resolve(a[0], "std::sync::Arc", "new")
                return rec(args[0])
            if n in self.closures:
                self.resolve(x, "std::ops::Fn", "call")
                pats, body = self.closures[n]
                sub = env.copy()
                for p, v in zip(pats, args, strict=True):
                    sub[p[1]] = rec(v)
                return self.expr(body, sub)
        return super().expr(x, env)

    def statement(self, s, env, tail):
        k, *a = node(s)

        def rec(x):
            return self.expr(x, env)

        if k == "let":
            p, t, v = a
            if tag(v) == "closure":
                self.closures[binding(p)] = node(v)[1:]
                return
            if p[0] == "slice":
                values = rec(v)
                for i, b in enumerate(p[1]):
                    if b[0] != "_":
                        arg = self.temp(binding(b))
                        self.out.append(var(arg, at(values, i)))
                        env[b[1]] = arg
                return
        if k in ("value", "semi"):
            x = a[0]
            kind, *args = node(x)
            if kind == "if" and tag(args[0]) == "let" and args[2] is None:
                _, p, src = node(args[0])
                if not (p[:2] == ["variant", "Some"]):
                    raise ValueError(
                        "unsupported Rust shape, expected p[:2] == ['variant', 'Some']"
                    )
                condition = rec(src)
                inner = env.copy()
                inner[p[2][0][1]] = condition
                top = self.out
                self.out = []
                for st in args[1]:
                    self.statement(st, inner, False)
                top.append(["if", nullcheck(condition), self.out])
                self.out = top
                return
            if kind == "assign":
                lhs = rec(args[0])
                rhs = rec(args[1])
                if self.is_accumulator:
                    self.out.append(var("updated", rhs, "u64"))
                    self.out.append(ret("updated"))
                else:
                    self.out.append(setval(lhs, rhs))
                return
            if kind == "call":
                fname = node(args[0])[1]
                params = args[1]
                if fname in self.accumulators:
                    target = node(params[0])
                    if not (target[:2] == ["borrow", True]):
                        raise ValueError(
                            "unsupported Rust shape, expected target[:2] == ['borrow', True]"
                        )
                    place = rec(target[2])
                    self.out.append(setval(place, invoke(fname, place, rec(params[1]))))
                    return
                if fname == "std::mem::take":
                    target = node(params[0])
                    if not (target[:2] == ["borrow", True]):
                        raise ValueError(
                            "unsupported Rust shape, expected target[:2] == ['borrow', True]"
                        )
                    place = rec(target[2])
                    self.out.extend(
                        [var("saved", place), setval(place, ["empty"]), ret("saved")]
                    )
                    return
            if kind == "method":
                recv, m, params = args
                if m == "push":
                    self.resolve(x, "std::vec::Vec", "push")
                    self.out.append(call(rec(recv), "append", rec(params[0])))
                    return
                if m == "find":
                    self.resolve(x, "std::iter::Iterator", "find")
                    it, _, _ = self.method(recv)
                    _, opt_expr, field_name = node(it)
                    if not (tag(opt_expr) == "try"):
                        raise ValueError(
                            "unsupported Rust shape, expected tag(opt_expr) == 'try'"
                        )
                    source = rec(node(opt_expr)[1])
                    _, pats, cond = node(params[0])
                    key = binding(pats[0])
                    head = env.copy()
                    head[pats[0][1]] = key
                    top = self.out
                    self.out = []
                    pred = self.expr(cond, head)
                    self.out.append(guard(pred, ret(key)))
                    body = self.out
                    self.out = top
                    self.out.extend(
                        [
                            var("available", source),
                            guard(
                                nullcheck("available"),
                                ["for", key, mb("available", field_name), None, body],
                            ),
                            ret(None),
                        ]
                    )
                    return
                if m == "unwrap_or_default" and self.t[tuple(x["at"])].startswith(
                    "std::vec::Vec"
                ):
                    self.resolve(x, "std::option::Option", m)
                    self.out.extend(
                        [
                            var("found", rec(recv)),
                            guard(
                                nullcheck("found"),
                                var("snapshot", "found", ["copy", self.result]),
                                ret("snapshot"),
                            ),
                            ret(["empty"]),
                        ]
                    )
                    return
            if (
                tail
                and kind == "field"
                and self.result in ("CpuChunkObservation", "LaunchGeometry")
            ):
                value = rec(x)
                fields = []
                for key, t, _ in self.fields(self.result):
                    v = mb(value, key)
                    if t[0] == "list":
                        self.out.append(var(key, v, ["copy", t]))
                        v = key
                    fields.append([key, v])
                self.out.append(ret(obj(self.result, fields)))
                return
            if kind == "method" and args[1] == "insert":
                self.resolve(x, "std::collections::BTreeMap", "insert")
                self.out.append(
                    setval(at(rec(args[0]), rec(args[2][0])), rec(args[2][1]))
                )
                return
        return super().statement(s, env, tail)

    def function(self, owner, item):
        _, n, params, ret_ty, body, special = node(item)
        self.owner = owner
        self.used = set()
        self.out = []
        self.closures = {}
        self.is_accumulator = n in self.accumulators
        if not owner and not self.is_accumulator:
            return super().function(owner, item)
        env = {}
        args = []
        for p, t in params:
            a = binding(p)
            if a == "self":
                if owner == "KernelEngine":
                    continue
                a = "ctx" if owner == "LaunchContext" else "registry"
                typ = ["mut" if t[0] == "mut" or p[2] else "ref", owner]
            elif a == "_source":
                continue
            elif a == "_entry":
                continue
            elif t[0] == "mut" and self.is_accumulator:
                typ = self.ty(t[1])
            elif named(t) == "F" and n == "with_kernel":
                typ = "Kernel"
            elif (
                t[0] == "unsupported"
                and t[1] == "ImplTrait"
                and n == "record_fault_fact"
            ):
                typ = "string"
            else:
                typ = self.ty(t)
                if t[0] == "ref" and typ == ["list", "u8"]:
                    typ = ["ref", typ]
            if a == "entry":
                a = "entry_name"
            if a == "kernel":
                a = "callback"
            env[p[1]] = a
            self.used.add(a)
            args.append([a, typ])
        self.result = self.ty(ret_ty) if not self.is_accumulator else args[0][1]
        if n == "new":
            n = "new_" + ("context" if owner == "LaunchContext" else "registry")
        if owner == "KernelEngine":
            n = "default_" + n
        if n == "write":
            n = "queue_write"
        for pos, s in enumerate(body):
            self.statement(s, env, pos == len(body) - 1 and self.result is not None)
        if self.is_accumulator:
            self.out.append(ret(args[0][0]))
        return ["fn", n, args, self.result, self.out]

    def build(self, registry=False, access=False):
        self.accumulators = {
            node(x)[1]
            for owner, x in self.functions
            if not owner
            and node(x)[2][0][1][0] == "mut"
            and named(node(x)[2][0][1][1]) == "Option"
        }
        out = self.partition()
        self.layouts = {}
        for n, fields in next(
            node(x)[2]
            for x in self.items
            if tag(x) == "enum" and node(x)[1] == "Binding"
        ):
            self.layouts[n] = [
                [key or "payload", self.ty(t)]
                for key, t in fields
                if named(t) != "DirectPtr"
            ]
        out.append(["union", "Binding", list(self.layouts.items())])
        for n in [
            "CpuChunkObservation",
            "LaunchGeometry",
            "BufferWindow",
            "LaunchWindow",
            "ChunkPlace",
            "PendingWrite",
            "LaunchContext",
        ]:
            out.append(["class", n, self.fields(n)])
        if registry:
            out.extend(
                [
                    [
                        "type",
                        "Kernel",
                        ["callback", [["mut", "LaunchContext"]], "void", "string"],
                    ],
                    ["class", "ClosureEngine", self.fields("ClosureEngine")],
                ]
            )
        for owner, item in self.functions:
            f = node(item)
            name = f[1]
            if not owner and name not in self.accumulators:
                continue
            if owner == "DirectPtr" or name == "direct_target" or not f[4]:
                continue
            if owner in ("ClosureEngine", "KernelEngine") and not registry:
                continue
            if (
                name in ("buffer", "buffer_len", "is_direct", "bytes", "write")
                and not access
            ):
                continue
            out.append(self.function(owner, item))
        return out

    def context(self):
        return self.build()

    def registry(self):
        return self.build(True)
