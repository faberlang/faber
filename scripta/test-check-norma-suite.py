#!/usr/bin/env python3
"""Fixture tests for scripta/check-norma-suite: route visibility and route coverage."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKER = ROOT / "scripta" / "check-norma-suite"


def load_checker():
    loader = importlib.machinery.SourceFileLoader("check_norma_suite", str(CHECKER))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def route_visibility_test() -> int:
    """Class-level public visibility does not expose private/internal methods."""

    module = load_checker()
    with tempfile.TemporaryDirectory(prefix="corpus-suite-routes-") as directory:
        root = Path(directory) / "radix"
        source = root / "native/norma/src/resource.fab"
        source.parent.mkdir(parents=True)
        source.write_text(
            "@ public\n"
            "class Resource {\n"
            "    @ internal\n"
            "    fn native_id() → int { return 1 }\n"
            "    @ private\n"
            "    fn owner_id() → int { return 1 }\n"
            "    fn close() → void { return }\n"
            "}\n"
        )
        # A retained source copy of the retired module is not importable.
        (source.parent / "math.fab").write_text("@ public\nfn sin(x: float) → float { return x }\n")
        surface, _ = module.norma_surface(root)
        assert "norma:math.sin" not in surface
        assert surface["norma:resource.Resource.native_id"] is False
        assert surface["norma:resource.Resource.owner_id"] is False
        assert surface["norma:resource.Resource.close"] is True

    print("Norma class method visibility fixtures passed")
    return 0


def route_coverage_test() -> int:
    """The norma route gate: a public route is reached by a suite case, or
    the gate names it. Case ids are package paths under corpus/norma."""

    module = load_checker()
    with tempfile.TemporaryDirectory(prefix="corpus-suite-routes-") as directory:
        root = Path(directory) / "radix"
        source = root / "native" / "norma" / "src" / "leaf.fab"
        source.parent.mkdir(parents=True)
        source.write_text(
            "@ public\n"
            "fn alpha(x: int) → int { return x }\n"
            "@ public\n"
            "fn beta(x: int) → int { return x }\n"
            "@ public\n"
            "fn gamma(x: int) → int { return x }\n"
            "@ public\n"
            "fn delta(x: int) → int { return x }\n"
        )
        facade = root / "native" / "norma" / "src" / "facade.fab"
        facade.write_text(
            'import from "norma:leaf" public let leaf\n'
            '@ public\n'
            'fn relay(x: int) → int { return leaf.delta(x) }\n'
        )
        package = root / "corpus" / "norma" / "pure" / "lane-pin"
        (package / "src").mkdir(parents=True)
        (package / "faber.toml").write_text(
            '[package]\nname = "lane-pin"\nversion = "0.1.0"\nedition = "balbus"\n\n'
            '[paths]\nsource = "src"\nentry = "main.fab"\n\n'
            '[build]\ntarget = "rust"\nkind = "bin"\n'
        )
        (package / "src" / "main.fab").write_text(
            'import from "norma:leaf" leaf\n'
            'import from "norma:facade" let facade\n\n'
            "main {\n"
            "    print leaf.alpha(1)\n"
            "    print facade.relay(1)\n"
            "}\n"
        )
        implicit_package = root / "corpus" / "norma" / "pure" / "lane-pin-implicit"
        (implicit_package / "src").mkdir(parents=True)
        (implicit_package / "faber.toml").write_text(
            '[package]\nname = "lane-pin-implicit"\nversion = "0.1.0"\nedition = "balbus"\n\n'
            '[paths]\nsource = "src"\nentry = "main.fab"\n\n'
            '[build]\ntarget = "rust"\nkind = "bin"\n'
        )
        (implicit_package / "src" / "main.fab").write_text(
            'import from "norma:leaf"\n\n'
            "main {\n"
            "    print leaf.beta(1)\n"
            "}\n"
        )
        selected_package = root / "corpus" / "norma" / "pure" / "lane-pin-selected"
        (selected_package / "src").mkdir(parents=True)
        (selected_package / "faber.toml").write_text(
            '[package]\nname = "lane-pin-selected"\nversion = "0.1.0"\nedition = "balbus"\n\n'
            '[paths]\nsource = "src"\nentry = "main.fab"\n\n'
            '[build]\ntarget = "rust"\nkind = "bin"\n'
        )
        (selected_package / "src" / "main.fab").write_text(
            'import from "norma:leaf" let { gamma }\n\n'
            "main {\n"
            "    print gamma(1)\n"
            "}\n"
        )
        covering = module.norma_covering(root)
        assert covering["norma:facade.relay"] == {"pure/lane-pin"}
        assert covering["norma:leaf.delta"] == {"pure/lane-pin"}
        assert covering["norma:leaf.alpha"] == {"pure/lane-pin"}
        assert covering["norma:leaf.beta"] == {"pure/lane-pin-implicit"}
        assert covering["norma:leaf.gamma"] == {"pure/lane-pin-selected"}
        _rows, problems = module.norma_route_coverage(root)
        assert not any("no proof case" in problem for problem in problems), problems

    print("Norma route coverage fixtures passed")
    return 0


def receiver_attribution_test() -> int:
    """Matching method names do not turn a Collector call into a Console call."""
    module = load_checker()
    with tempfile.TemporaryDirectory(prefix="norma-receiver-") as directory:
        root = Path(directory)
        src = root / "native/norma/src"
        src.mkdir(parents=True)
        (src / "console.fab").write_text("@ public\nclass ConsoleOut {\n    fn flush() → void { return }\n}\n")
        (src / "sink.fab").write_text("@ public\nclass Collector {\n    fn flush() → void { return }\n}\n@ public\nfn via(Collector c) → void {\n    c.flush()\n}\n")
        package = root / "corpus/norma/pure/collector"
        (package / "src").mkdir(parents=True)
        (package / "faber.toml").write_text("")
        (package / "src/main.fab").write_text(
            'import from "norma:console"\nimport from "norma:sink"\n'
            'main {\n    mut sink.Collector c ← sink.Collector {}\n    c.flush()\n    sink.via(c)\n}\n'
        )
        covering = module.norma_covering(root)
        assert covering["norma:sink.Collector.flush"] == {"pure/collector"}
        assert not covering["norma:console.ConsoleOut.flush"]
        (package / "src/main.fab").write_text(
            'import from "norma:console"\nimport from "norma:sink"\n'
            'main {\n    let console.ConsoleOut out ← console.ConsoleOut {}\n    out.flush()\n}\n'
        )
        reversed_covering = module.norma_covering(root)
        assert reversed_covering["norma:console.ConsoleOut.flush"] == {"pure/collector"}
        assert not reversed_covering["norma:sink.Collector.flush"]
        (package / "src/main.fab").write_text(
            'import from "norma:console"\nimport from "norma:sink"\n'
            'main {\n    # sink.Collector c\n    let console.ConsoleOut c ← console.ConsoleOut {}\n    c.flush()\n}\n'
        )
        assert module.norma_covering(root)["norma:console.ConsoleOut.flush"] == {"pure/collector"}
        surface, edges = module.norma_surface(root)
        assert "norma:sink.Collector.flush" in edges["norma:sink.via"]
        assert "norma:console.ConsoleOut.flush" not in edges["norma:sink.via"]
    print("Norma receiver attribution fixture passed")
    return 0


def exception_path_test() -> int:
    module = load_checker()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "native/norma/src/leaf.fab"
        source.parent.mkdir(parents=True)
        source.write_text("@ public\nfn alpha() → int { return 1 }\n")
        record = root / module.NORMA_ROUTE_RECORD
        record.parent.mkdir(parents=True)
        def write(path):
            record.write_text('[not-applicable]\n"norma:leaf.alpha" = { reason = "fixture", path = "' + path + '" }\n')
        write("missing/file.fab")
        assert any("nonexistent repository path" in p for p in module.norma_route_coverage(root)[1])
        write("native/norma/src/leaf.fab")
        assert not module.norma_route_coverage(root)[1]
        write("native/norma/src")
        assert not module.norma_route_coverage(root)[1]
        write("../outside")
        assert any("nonexistent repository path" in p for p in module.norma_route_coverage(root)[1])
    print("Norma exception path fixtures passed")
    return 0


def kir_import_closure_test() -> int:
    """Keep the KIR reader's entire source import graph on its pure wire stack."""
    allowed = {
        "kir", "ir/document", "ir/wire", "sexp", "json",
        "value", "fault", "encoding", "crypto",
    }
    allowed_prefixes = ("kir/", "json/", "encoding/", "crypto/")
    import_line = re.compile(r'^[ \t]*(?:import|importa)\b[^\n]*', re.M)
    imports = re.compile(r'^(?:import[ \t]+from|importa[ \t]+ex)[ \t]+"([^"\n]+)"')

    def closure(src: Path) -> set[str]:
        src = src.resolve()
        pending = [src / "kir.fab"]
        seen = set()
        while pending:
            path = pending.pop().resolve()
            try:
                module = path.relative_to(src).with_suffix("").as_posix()
            except ValueError:
                raise AssertionError(f"import escapes Norma source: {path}") from None
            ok = module in allowed or module.startswith(allowed_prefixes)
            assert path.suffix == ".fab" and ok, f"forbidden KIR dependency: {path}"
            if module in seen:
                continue
            assert path.is_file(), f"missing KIR dependency: {path}"
            seen.add(module)
            for line in import_line.findall(path.read_text(encoding="utf-8")):
                match = imports.match(line.strip())
                assert match, f"unsupported import syntax in {path}: {line}"
                name = match.group(1)
                if name.startswith(("norma:", "faber:")):
                    module_path = name.split(":", 1)[1]
                    assert module_path, f"empty stdlib import {name} in {path}"
                    pending.append(src / (module_path + ".fab"))
                elif name.startswith(("./", "../")):
                    pending.append(path.parent / (name + ".fab"))
                else:
                    raise AssertionError(f"forbidden import {name} in {path}")
        return seen

    reached = closure(ROOT / "native/norma/src")
    assert {"kir", "kir/body", "kir/program", "ir/wire", "sexp"} <= reached
    with tempfile.TemporaryDirectory() as directory:
        src = Path(directory)
        (src / "kir.fab").write_text('import from "norma:sexp"\n')
        (src / "sexp.fab").write_text('import from "./kir"\n')
        assert closure(src) == {"kir", "sexp"}  # cycles terminate
        (src / "kir.fab").write_text('import from "faber:sexp"\n')
        assert closure(src) == {"kir", "sexp"}  # canonical spelling resolves alike
        (src / "kir.fab").write_text('import from "norma:sexp"\n')
        for bad in ("norma:mir", "norma:hir", "norma:kir/private",
                    "faber:mir", "faber:kir/private", "faber:",
                    "rust:ffi", "../escape"):
            (src / "sexp.fab").write_text(f'import from "{bad}"\n')
            try:
                closure(src)
            except AssertionError:
                pass
            else:
                raise AssertionError(f"closure accepted {bad}")
        (src / "sexp.fab").write_text('importa ex "norma:air"\n')
        try:
            closure(src)
        except AssertionError:
            pass
        else:
            raise AssertionError("closure accepted Latin forbidden import")
        for line in ('import rust "ffi" let ffi', 'import { from = "norma:mir" }'):
            (src / "sexp.fab").write_text(line + "\n")
            try:
                closure(src)
            except AssertionError:
                pass
            else:
                raise AssertionError(f"closure accepted unsupported import: {line}")
        (src / "sexp.fab").unlink()
        try:
            closure(src)
        except AssertionError:
            pass
        else:
            raise AssertionError("closure accepted missing dependency")
    print(f"Norma KIR import closure: {len(reached)} allowed modules")
    return 0


if __name__ == "__main__":
    raise SystemExit(route_visibility_test() + route_coverage_test() + receiver_attribution_test() + exception_path_test() + kir_import_closure_test())
