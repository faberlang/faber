"""Translate the supported constructs from the rustc tree with resolved call guards."""

from lower import Lower, binding, binop, node, read, tag, var


def invoke(n, *args):
    return ["call", n, list(args)]


def obj(n, fields):
    return ["as", n, ["object", fields]]


def opt(t):
    return ["union", t, "none"]


def named(t):
    return t[1] if t[0] == "named" else None


def fns(items):
    for item in items:
        v = node(item)
        if v[0] == "fn":
            yield "", item
        if v[0] == "impl":
            for m in v[3]:
                if tag(m) == "fn":
                    yield v[1][1], m
        if v[0] == "trait":
            for m in v[2]:
                if tag(m) == "fn":
                    yield v[1], m


class Engine(Lower):
    def __init__(self, inputs):
        super().__init__("engine", inputs)
        self.items = read(inputs / "engine.json")
        self.functions = list(fns(self.items))
        self.records = {
            node(v)[1]: node(v)[2]
            for v in self.items + read(inputs / "runtime.json")
            if tag(v) == "class"
        }
        self.report = []

    def resolve(self, x, prefix, suffix):
        site = tuple(x["at"])
        target = self.methods.get(site, "")
        if not target.startswith(prefix) or not target.endswith("::" + suffix):
            raise ValueError((site, target, prefix, suffix))
        self.trace.append([site, target])

    def ty(self, t):
        if t is None:
            return None
        if t[0] == "ref":
            return self.ty(t[1])
        if t[0] in ["array", "slice"]:
            return ["list", self.ty(t[1])]
        if t[0] == "tuple":
            return ["tuple", *map(self.ty, t[1])]
        if t[0] != "named":
            raise ValueError(("type", t))
        _, n, args = t
        if n == "Range" and named(args[0]) == "u64":
            return "Span64"
        if n == "Arc":
            return self.ty(args[0])
        if n == "Option":
            return opt(self.ty(args[0]))
        if n == "Vec":
            return ["list", self.ty(args[0])]
        if n == "BTreeMap":
            return ["map", *map(self.ty, args)]
        if args:
            raise ValueError(t)
        return {
            "Self": self.owner,
            "usize": "u64",
            "str": "string",
            "String": "string",
            "LaunchId": "u64",
        }.get(n, n)

    def temp(self, n):
        name = n
        while name in self.used:
            name += "_value"
        self.used.add(name)
        return name

    def expr(self, x, env):
        k, *a = node(x)

        def rec(v):
            return self.expr(v, env)

        if k == "lit" and a[0] == "Bool":
            return a[1] == "true"
        if k == "range":
            if not (all((self.t[tuple(part["at"])] == "u64" for part in a))):
                raise ValueError(
                    "unsupported Rust shape, expected all((self.t[tuple(part['at'])] == 'u64' for part in a))"
                )
            return obj("Span64", [["start", rec(a[0])], ["end", rec(a[1])]])
        if k == "method":
            r, m, args = a
            if m == "unwrap_or" and tag(r) == "call" and tag(node(r)[1]) == "path":
                _, callee, vals = node(r)
                dst = node(callee)[1].split("::")[0]
                if node(args[0]) != ["path", dst + "::MAX"]:
                    raise ValueError("non-max fallback")
                self.resolve(x, "std::result::Result", "unwrap_or")
                self.resolve(callee, "std::convert::TryFrom", "try_from")
                self.resolve(args[0], "core::num::", "MAX")
                src = self.t[tuple(vals[0]["at"])]
                if (src, dst) == ("usize", "u64"):
                    return rec(vals[0])
                if (src, dst) == ("u64", "u32"):
                    return binop("Minimum", rec(vals[0]), 2**32 - 1)
                raise ValueError((src, dst))
            if m in ["saturating_add", "saturating_mul"]:
                self.resolve(x, "core::num::<impl u64>", m)
                op = "Add" if m.endswith("add") else "Mul"
                value = binop(op, rec(r), rec(args[0]))
                tmp = self.temp("capped")
                self.out.append(var(tmp, value, ["saturating", "u64"]))
                return tmp
        if k == "call":
            _, n = node(a[0])
            args = a[1]
            if n == "u64::from":
                self.resolve(a[0], "std::convert::From", "from")
                src = self.t[tuple(args[0]["at"])]
                if src == "bool":
                    return ["cond", rec(args[0]), 1, 0]
                if src == "u32":
                    return rec(args[0])
                raise ValueError(src)
        return super().expr(x, env)

    def statement(self, stmt, env, tail):
        k, *a = node(stmt)
        if k == "let":
            pat, t, x = a
            if pat[0] == "tuple" and tag(x) == "tuple":
                new = {}
                for p, r in zip(pat[1], node(x)[1], strict=True):
                    name = self.temp(binding(p))
                    self.out.append(
                        var(
                            name,
                            self.expr(r, env),
                            self.ty(["named", self.t[tuple(r["at"])], []]),
                        )
                    )
                    new[p[1]] = name
                env.update(new)
                return
            name = self.temp(binding(pat))
            value = self.expr(x, env)
            inferred = self.t.get(tuple(x["at"]), "_")
            typ = self.ty(t) if t else inferred if inferred in ("u64", "u32") else "_"
            self.out.append(var(name, value, typ, "mut" if pat[2] else "let"))
            env[pat[1]] = name
            return
        if k == "value" and tail:
            self.out.append(["return", self.expr(a[0], env)])
            return
        raise ValueError(("statement", stmt))

    def function(self, owner, item):
        _, name, params, ret, body, complex_sig = node(item)
        self.owner = owner
        self.used = set()
        self.out = []
        env = {}
        args = []
        for p, t in params:
            arg = self.temp(binding(p))
            args.append([arg, self.ty(t)])
            env[p[1]] = arg
        result = self.ty(ret)
        for pos, s in enumerate(body):
            self.statement(s, env, pos == len(body) - 1 and result is not None)
        return ["fn", name, args, result, self.out]

    def partition(self):
        self.owner = ""
        out = [["class", "Span64", [["start", "u64"], ["end", "u64"]]]]
        for i in self.items:
            if tag(i) == "const":
                _, name, ty, init = node(i)
                out.append(var(name, self.expr(init, {}), self.ty(ty), "const"))
        for owner, item in self.functions:
            if not owner and node(item)[1] != "add_observation":
                out.append(self.function(owner, item))
        return out
