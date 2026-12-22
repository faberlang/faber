"""Closed structural translations over rustc AST + type-checked call identities."""

import json
from pathlib import Path


def read(f):
    return json.loads(Path(f).read_bytes())


def node(a):
    return a["node"]


def tag(a):
    return node(a)[0]


def binop(op, a, b):
    return ["bin", op, a, b]


def at(x, i):
    return ["at", x, i]


def call(x, m, *args):
    return ["call", ["member", x, m], list(args)]


def var(n, x, ty="_", mode="let"):
    return ["var", mode, n, ty, x]


def nullcheck(n):
    return binop("NotEq", n, None)


def field(x, n):
    return at(x, int(n)) if n.isdigit() else ["member", x, n]


def safe(n):
    return {
        "own": "local_groups",
        "write": "pending",
        "ref": "view",
        "from": "source",
    }.get(n, n)


def binding(p):
    if p[0] != "bind":
        raise ValueError(p)
    return safe(p[1])


def project(p, x, env):
    if p[0] == "tuple":
        for j, q in enumerate(p[1]):
            project(q, at(x, j), env)
    elif p[0] == "ref":
        project(p[1], x, env)
    elif p[0] == "bind":
        env[p[1]] = x
    elif p[0] != "_":
        raise ValueError(p)


def conjunction(expr):
    if node(expr)[:2] == ["binary", "And"]:
        return conjunction(node(expr)[2]) + conjunction(node(expr)[3])
    return [expr]


def typ(t):
    k, *a = t
    if k == "ref":
        return ["ref", typ(a[0])]
    if k == "slice":
        return ["list", typ(a[0])]
    if k == "tuple":
        return ["tuple", *map(typ, a[0])]
    if k == "named":
        n, args = a
        args = list(map(typ, args))
        if n == "Option":
            return ["union", *args, "none"]
        if n in ("Vec", "BTreeMap"):
            return ["list" if n == "Vec" else "map", *args]
        if not args:
            return {"usize": "u64", "str": "string", "String": "string"}.get(n, n)
    raise ValueError("unsupported type " + str(t))


class Lower:
    def __init__(self, module, inputs):
        self.inputs = inputs
        self.name = module
        self.t = {}
        self.methods = {}
        self.trace = []
        self.types = {}
        self.aliases = {}
        for path, start, end, ty, m in map(
            json.loads, (inputs / "types.jsonl").read_bytes().splitlines()
        ):
            if path == "src/" + module + ".rs":
                self.t[start, end] = ty
                if m:
                    self.methods[start, end] = m

    def method(self, x):
        _, recv, m, args = node(x)
        owner = {
            "min": "std::cmp::Ord::",
            "max": "std::cmp::Ord::",
            "is_none_or": "std::option::Option",
            "map": "std::iter::Iterator::",
            "filter": "std::iter::Iterator::",
            "iter": "core::slice::",
            "into_iter": "std::iter::IntoIterator::",
            "enumerate": "std::iter::Iterator::",
            "last_mut": "core::slice::",
            "extend": "std::iter::Extend::",
            "push": "std::vec::Vec",
            "entry": "std::collections::BTreeMap",
            "or_default": "std::collections::btree_map::Entry",
            "sort_unstable": "core::slice::",
            "len": "std::vec::Vec",
            "is_empty": "std::vec::Vec",
        }[m]
        resolved = self.methods.get(tuple(x["at"]), "")
        if not resolved.startswith(owner) or not resolved.endswith("::" + m):
            raise ValueError((m, resolved, x["at"]))
        self.trace.append([x["at"], resolved])
        return recv, m, args

    def expr(self, x, env):
        k, *a = node(x)

        def rec(v):
            return self.expr(v, env)

        if k == "path":
            n = a[0]
            if n == "None":
                return None
            return env.get(n, safe(n))
        if k == "lit":
            if a[0] == "Integer":
                return int(a[1].replace("_", ""))
            if a[0] == "Str":
                return ["lit", a[1]]
        if k == "field":
            return field(rec(a[0]), a[1])
        if k == "tuple":
            return ["array", list(map(rec, a[0]))]
        if k == "struct":
            return ["as", a[0], ["object", [[key, rec(v)] for key, v in a[1]]]]
        if k == "borrow" and not a[0]:
            return rec(a[1])
        if k == "unary" and a[0] == "Not":
            return ["not", rec(a[1])]
        if k == "binary":
            op = {"Ne": "NotEq", "Le": "LtEq", "Ge": "GtEq", "Rem": "Mod"}.get(
                a[0], a[0]
            )
            return binop(op, rec(a[1]), rec(a[2]))
        if k == "call":
            operator, n = node(a[0])
            if operator != "path":
                raise ValueError("computed callee")
            if n == "Some":
                if not self.t.get(tuple(x["at"]), "").startswith(
                    "std::option::Option<"
                ):
                    raise ValueError("unknown Some")
                return rec(a[1][0])
            if n in ("Vec::new", "BTreeMap::new", "Vec::with_capacity"):
                site = a[0]["at"]
                resolved = self.methods.get(tuple(site), "")
                owner = (
                    "std::vec::Vec::"
                    if n.startswith("Vec::")
                    else "std::collections::BTreeMap::"
                )
                if not resolved.startswith(owner) or not resolved.endswith(
                    "::" + n.split("::")[1]
                ):
                    raise ValueError((site, n, resolved))
                self.trace.append([site, resolved])
            if n in ("Vec::new", "BTreeMap::new") and not a[1]:
                return ["empty"]
            if (
                n == "Vec::with_capacity"
                and len(a[1]) == 1
                and tag(a[1][0]) == "method"
                and self.method(a[1][0])[1] == "len"
            ):
                return ["empty"]
        if k == "method":
            receiver, m, args = self.method(x)
            r = rec(receiver)
            if m == "len":
                return call(r, "length")
            if m == "is_empty":
                return binop("Eq", call(r, "length"), 0)
            if m in ("min", "max"):
                return binop("Minimum" if m == "min" else "Maximum", r, rec(args[0]))
            if m in ("into_iter", "iter"):
                return r
            if m == "is_none_or":
                _, pats, body = node(args[0])
                scope = env.copy()
                project(pats[0], r, scope)
                return binop("Or", binop("Eq", r, None), self.expr(body, scope))
        raise ValueError(("expression", x))

    def push(self, x, env):
        r, op, args = self.method(x)
        out = []
        if tag(r) == "method" and node(r)[2] == "or_default":
            entry, _, _ = self.method(r)
            owner, method, keys = self.method(entry)
            if (
                method != "entry"
                or tag(owner) != "path"
                or tag(keys[0]) not in ("path", "field")
            ):
                raise ValueError("entry")
            obj = self.expr(owner, env)
            key = self.expr(keys[0], env)
            dest = at(obj, key)
            out.append(["if", binop("NotMember", key, obj), [["set", dest, ["empty"]]]])
        else:
            dest = self.expr(r, env)
        if op == "push":
            out.append(call(dest, "append", self.expr(args[0], env)))
        elif op == "extend":
            source, how, fs = self.method(args[0])
            if how != "map":
                raise ValueError(how)
            _, pats, body = node(fs[0])
            scope = env.copy()
            project(pats[0], "pair", scope)
            out.append(
                [
                    "for",
                    "pair",
                    self.expr(source, env),
                    None,
                    [call(dest, "append", self.expr(body, scope))],
                ]
            )
        else:
            raise ValueError(op)
        return out

    def loop(self, x, env):
        _, pat, it, body = node(x)
        pre = []
        coord = None
        scope = env.copy()
        if tag(it) == "method" and node(it)[2] == "enumerate":
            src, _, _ = self.method(it)
            coord, binder = map(binding, pat[1])
            source = self.expr(src, env)
        elif tag(it) == "method" and node(it)[2] == "filter":
            src, _, fs = self.method(it)
            binder = binding(pat)
            source = self.expr(src, env)
            _, pats, predicate = node(fs[0])
            project(pats[0], binder, scope)
            test = self.expr(predicate, scope)
            if test[0] == "not" and test[1][0:2] == ["bin", "Eq"]:
                test = ["bin", "NotEq", *test[1][2:]]
            return [
                ["for", binder, source, None, [["if", test, self.block(body, scope)]]]
            ]
        else:
            source = self.expr(it, env)
            kind = self.t[tuple(it["at"])]
            if kind.startswith("std::collections::BTreeMap"):
                # Rust consumes a BTreeMap in key order. Faber map iteration is not ordered.
                key, values = map(binding, pat[1])
                binder = key
                keys = source + "_keys"
                pre.append(var(keys, ["sort", source, None, None]))
                items = at(source, key)
                source = keys
                first = node(body[0])
                if first[0] != "semi" or tag(first[1]) != "method":
                    raise ValueError("map consumer")
                target, op, args = self.method(first[1])
                if op != "sort_unstable" or self.expr(target, env) != values:
                    raise ValueError("sorted map values")
                types = self.types[self.expr(it, env)][2][1]
                elem = (
                    self.aliases.get(types, types) if isinstance(types, str) else types
                )
                if elem[0] != "tuple":
                    raise ValueError("tuple order")
                # BTreeMap iteration and both lexicographic sorts affect which conflict wins.
                order = ["array", [at("key_item", j) for j in range(len(elem) - 1)]]
                body = body[1:]
                orderby = var(values, ["sort", items, "key_item", order])
                return pre + [
                    ["for", binder, source, None, [orderby, *self.block(body, scope)]]
                ]
            elif pat[0] == "bind":
                binder = binding(pat)
            else:
                binder = "interval" if pat[0] == "ref" else "pair"
                project(pat, binder, scope)
        return pre + [["for", binder, source, coord, self.block(body, scope)]]

    def last_mut(self, x, env):
        _, subject, arms = node(x)
        src, m, args = self.method(subject)
        if m != "last_mut" or len(arms) != 2:
            raise ValueError("match shape")
        p, guard, update = arms[0]
        wild, otherwise, append = arms[1]
        if (
            p[:2] != ["variant", "Some"]
            or wild != ["_"]
            or otherwise is not None
            or tag(update) != "assign"
        ):
            raise ValueError("guarded last")
        arr = self.expr(src, env)
        last = binding(p[2][0])
        scope = env.copy()
        project(p[2][0], last, scope)
        fields = self.types[arr][1]
        _, place, rhs = node(update)
        if (
            fields[0] != "tuple"
            or tag(place) != "field"
            or self.expr(node(place)[1], scope) != last
        ):
            raise ValueError("tuple update")
        idx = int(node(place)[2])
        values = [
            self.expr(rhs, scope) if j == idx else at(last, j)
            for j in range(len(fields) - 1)
        ]
        # Replace the tuple stored in the list, preserving last_mut write-through.
        repl = ["set", at(arr, binop("Sub", call(arr, "length"), 1)), ["array", values]]
        return [
            var(last, call(arr, "last")),
            [
                "if",
                binop("And", nullcheck(last), self.expr(guard, scope)),
                [repl],
                self.push(append, env),
            ],
        ]

    def block(self, stmts, env, tail=False):
        out = []
        for pos, s in enumerate(stmts):
            k, *a = node(s)
            if k == "let":
                p, t, val = a
                name = binding(p)
                ty = typ(t) if t else "_"
                self.types[name] = ty
                out.append(var(name, self.expr(val, env), ty, "mut" if p[2] else "let"))
                continue
            if k not in ("semi", "value"):
                raise ValueError(k)
            x = a[0]
            kind, *args = node(x)
            if kind == "for":
                out.extend(self.loop(x, env))
            elif kind == "method" and args[1] in ("push", "extend"):
                out.extend(self.push(x, env))
            elif kind == "match":
                out.extend(self.last_mut(x, env))
            elif kind == "if" and args[2] is None:
                tests = conjunction(args[0])
                scope = env.copy()
                pred = None
                for test in tests:
                    if tag(test) == "let":
                        _, pat, src = node(test)
                        if pred or pat[:2] != ["variant", "Some"]:
                            raise ValueError("let chain")
                        value = self.expr(src, env)
                        project(pat[2][0], value, scope)
                        pred = nullcheck(value)
                    else:
                        check = self.expr(test, scope)
                        pred = check if pred is None else binop("And", pred, check)
                out.append(["if", pred, self.block(args[1], scope)])
            elif kind == "return":
                out.append(["return", self.expr(args[0], env)])
            elif kind == "assign":
                out.append(["set", self.expr(args[0], env), self.expr(args[1], env)])
            elif k == "value" and tail and pos == len(stmts) - 1:
                out.append(["return", self.expr(x, env)])
            else:
                raise ValueError(("statement", x))
        return out

    def decl(self, x):
        k, *a = node(x)
        if k == "type":
            self.aliases[a[0]] = typ(a[1])
            return ["type", a[0], typ(a[1])]
        if k == "class":
            return ["class", a[0], [[n, typ(t)] for n, t in a[1]]]
        if k == "fn" and not a[4]:
            params = [[binding(p), typ(t)] for p, t in a[1]]
            return ["fn", a[0], params, typ(a[2]), self.block(a[3], {}, True)]
        raise ValueError(("item", k))

    def module(self):
        out = []
        for item in read(self.inputs / (self.name + ".json")):
            if tag(item) == "use":
                p = node(item)[1].split("::")
                if p == ["std", "collections", "BTreeMap"]:
                    continue
                if len(p) != 3 or p[0] != "crate":
                    raise ValueError(p)
                (definition,) = [
                    i
                    for i in read(self.inputs / (p[1] + ".json"))
                    if node(i)[:2] == ["class", p[2]]
                ]
                out.append(self.decl(definition))
            else:
                out.append(self.decl(item))
        return out
