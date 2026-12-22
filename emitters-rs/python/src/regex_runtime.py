import re as _faber_re
import unicodedata as _faber_ucd

# The `regex` runtime namespace of the Python target (regex-operations RX-10b).
#
# Engine: Python `re`, nothing Faber-owned matches text. A pattern is scanned
# once, in `regex.compile`: the scanner names every construct the dialect
# rejects (the stable ids of docs/design/regex-dialect.md), rewrites the
# spellings `re` reads differently (group names, anchors, dot, flags as
# per-atom scopes, `\w \d \s \b` as explicit ranges of the reference Unicode
# tables, ASCII POSIX classes, general-category properties) and hands the result
# to `re.compile`. The only owned matching rule is the iteration around
# `Pattern.search`: an empty match that starts where the previous match ended
# is skipped and the search resumes one code point later (PIN-EMPTY). Offsets
# are code points because Python strings index by code point (PIN-OFFSET).

_FABER_RX_W = "30,9;8,19;5,0;2,19;30,0;b,0;5,0;6,16;2,1e;2,1c9;5,b;f,4;8,0;2,0;12,74;2,1;3,3;2,0;7,0;2,2;2,0;2,13;2,52;2,8a;2,ac;2,25;3,0;7,28;9,2c;2,0;2,1;2,1;2,0;9,1a;5,3;1e,a;6,49;5,65;2,7;3,9;2,12;3,0;11,3a;3,64;f,35;5,0;3,0;3,2d;13,1b;5,a;6,17;2,5;9,4a;2,80;3,9;2,12;2,7;3,1;3,15;2,6;2,0;4,3;3,8;3,1;3,3;9,0;5,1;2,4;3,b;b,0;2,0;3,2;2,5;5,1;3,15;2,6;2,1;2,1;2,1;3,0;2,4;5,1;3,2;4,0;8,3;2,0;8,f;c,2;2,8;2,2;2,15;2,6;2,1;2,4;3,9;2,2;2,2;3,0;10,3;3,9;a,6;2,2;2,7;3,1;3,15;2,6;2,1;2,4;3,8;3,1;3,2;8,2;5,1;2,4;3,9;2,0;11,1;2,5;4,2;2,3;4,1;2,0;2,1;4,1;4,2;4,b;5,4;4,2;2,3;3,0;7,0;f,9;11,c;2,2;2,16;2,f;3,8;2,2;2,3;8,1;2,2;3,0;3,3;3,9;11,3;2,7;2,2;2,16;2,9;2,4;3,8;2,2;2,3;8,1;7,1;2,3;3,9;2,2;d,c;2,2;2,32;2,2;2,4;6,3;8,4;3,9;b,5;2,2;2,11;4,17;2,8;2,0;3,6;4,0;5,5;2,0;2,7;7,9;3,1;e,39;6,e;2,9;28,1;2,0;2,4;2,17;2,0;2,16;3,4;2,0;2,6;2,9;3,3;21,0;18,1;7,9;c,0;2,0;2,0;5,9;2,23;5,13;2,11;2,23;a,0;3a,49;7,4d;3,25;2,0;6,0;3,2a;2,14c;2,3;3,6;2,0;2,3;3,28;2,3;3,20;2,3;3,6;2,0;2,3;3,e;2,38;2,3;3,42;3,2;21,f;11,55;3,5;4,26b;3,10;2,19;6,4a;4,a;8,15;a,15;c,13;d,c;2,2;2,1;d,53;4,0;5,1;3,9;22,2;2,a;7,58;8,2a;6,45;b,1e;2,b;5,b;b,27;3,4;c,2b;5,19;7,9;27,1b;5,3e;2,1c;3,a;7,9;e,0;9,1e;32,4c;4,9;12,8;d,73;d,37;9,9;4,30;3,a;6,2a;3,2;11,2;2,26;6,215;3,5;3,25;3,5;3,7;2,0;2,0;2,0;2,1e;3,34;2,6;2,0;4,2;2,6;4,3;3,5;5,c;6,2;2,6;10,1;32,1;14,0;1d,0;e,0;11,c;34,20;12,0;5,0;3,9;2,0;4,4;7,0;2,0;2,0;2,3;2,a;3,3;6,4;5,0;12,28;32e,33;717,e4;7,8;d,25;2,0;6,0;3,37;8,0;10,17;a,6;2,6;2,6;2,6;2,6;2,6;2,6;2,6;2,1f;30,0;1d6,2;1a,e;2,4;3,4;5,55;3,1;3,2;2,59;2,3;6,2a;2,5d;12,1f;31,f;201,19bf;41,568c;44,2d;3,10c;4,1b;15,32;2,9;2,72;26,8;3,66;3,42;3,1;2,0;2,7;16,35;5,0;14,33;d,45;b,9;7,17;4,0;2,30;3,23;d,1c;4,40;f,a;7,1e;2,36;a,d;3,9;7,16;4,48;19,2;3,f;3,4;b,5;3,5;3,5;a,6;2,6;2,2a;2,d;7,7a;2,1;3,9;7,2ba3;d,16;5,30;2105,16d;3,69;27,6;d,4;6,b;2,c;2,4;2,0;2,1;2,1;2,6b;22,16a;13,3f;3,35;29,b;5,f;11,f;4,1;19,2;21,4;2,86;14,9;8,19;5,0;2,19;c,58;4,5;3,5;3,5;3,2;24,b;2,19;2,12;2,1;2,e;3,d;23,7a;46,34;89,0;83,1c;4,30;10,0;20,1f;e,1d;6,2a;6,1d;3,23;5,7;2,4;2b,9d;3,9;7,23;5,23;5,27;9,33;d,a;2,e;2,6;2,1;2,a;2,e;2,6;2,1;4,33;d,136;a,15;b,7;19,5;2,29;2,8;46,5;3,0;2,2b;2,1;4,0;3,16;b,16;a,1e;42,12;2,1;b,15;b,19;47,37;7,1;41,3;2,1;6,7;2,2;2,1c;3,2;5,0;21,1c;4,1c;24,7;2,1d;1a,35;b,15;b,12;e,11;6f,48;38,32;e,32;e,27;9,9;7,25;4,4;2,16;fb,29;2,1;4,1;11,2;38,20;b,0;9,20;20,15;2b,14;1c,16;a,46;20,f;a,3b;8,0;e,18;8,9;7,34;2,9;5,3;9,23;3,0;a,44;5,3;2,c;2,0;24,11;2,24;7,3;3f,6;2,0;2,3;2,e;2,9;8,3a;6,9;7,3;2,7;3,1;3,15;2,6;2,1;2,4;2,9;3,1;3,2;3,0;7,0;6,6;3,6;4,4;c,9;2,0;3,0;2,25;2,9;2,0;3,0;2,3;2,7;e,1;1e,4a;6,9;5,3;1f,45;2,0;9,9;a7,35;3,8;18,5;23,40;4,0;c,9;27,38;8,9;7,13;1d,1a;3,e;5,9;7,6;ba,3a;66,49;16,7;3,0;3,7;2,1;2,1d;2,1;3,8;d,9;47,7;3,2d;3,7;2,1;1c,3e;9,0;9,49;4,0;13,48;c8,20;10,9;7,8;2,2c;2,8;10,9;19,1d;3,15;2,d;4a,6;2,1;2,2b;4,0;2,1;2,8;9,9;7,5;2,1;2,24;2,1;2,5;8,9;137,16;a,10;2,28;4,4;e,a;56,0;50,399;67,6e;12,c3;a4d,60;10,42f;11,15;b,f9a;6,246;1aba,39;6c7,238;8,1e;2,9;7,4e;2,9;7,1d;3,4;c,36;a,3;d,9;a,14;6,12;1b1,2c;4,9;c7,3f;81,4a;5,38;8,10;41,1;2,1;c,1;f,17f7;9,4d5;2a,9;22e8,3;2,6;2,1;2,122;10,0;1e,2;3,0;f,3;9,18b;905,6a;6,c;4,8;8,9;4,1;1052,9;207,2d;3,16;21f,4;4,5;9,7;3,6;1f,3;95,2;1bc,54;2,46;2,1;3,0;3,1;3,3;2,b;2,0;2,6;2,40;2,3;3,7;2,6;2,1b;2,3;2,4;2,0;4,6;2,153;3,18;2,18;2,1e;2,18;2,1e;2,18;2,1e;2,18;2,1e;2,18;2,7;3,31;201,36;5,31;9,0;f,0;17,4;2,e;451,1e;7,5;d6,6;2,10;3,6;2,1;2,4;6,3d;22,0;71,2c;4,d;3,9;5,0;142,1e;12,39;1d7,29;d7,2a;1e6,6;2,3;2,1;2,e;2,c4;c,6;2a,4b;5,9;4a7,3;2,1a;2,1;2,0;3,0;2,9;2,3;2,0;2,0;7,0;5,0;2,0;2,0;2,2;2,1;2,0;3,0;2,0;2,0;2,0;2,0;2,1;2,0;3,3;2,6;2,3;2,3;2,0;2,9;2,10;6,2;2,4;2,10;275,19;7,19;7,19;a67,9;407,a6df;21,1039;7,dd;3,1681;f,1d30;10,26d;9a3,21d;5e3,134a;6,105f;add51,ef;"
_FABER_RX_D = "30,9;627,9;87,9;c7,9;19d,9;77,9;77,9;77,9;77,9;77,9;77,9;77,9;77,9;77,9;61,9;77,9;47,9;117,9;47,9;747,9;27,9;12d,9;81,9;a7,9;7,9;b7,9;57,9;87,9;7,9;89c7,9;2a7,9;27,9;c7,9;17,9;57,9;197,9;5317,9;587,9;887,9;7,9;31d,9;81,9;3d,9;91,9;117,9;157,9;77,9;177,9;67,9;7,13;4d,9;1a7,9;67,9;297,9;57,9;f7,9;47,9;1a7,9;41d7,9;927,9;57,9;87,9;217,9;5f77,9;ad5,31;941,9;1a7,9;1f7,9;f8,9;356,9;1297,9;"
_FABER_RX_S = "9,4;13,0;65,0;1b,0;15e0,0;980,a;1e,1;6,0;30,0;fa1,0;"
_FABER_RX_MAX = 0x10FFFF
_FABER_RX_POSIX = {
    "alnum": ((48, 57), (65, 90), (97, 122)),
    "alpha": ((65, 90), (97, 122)),
    "ascii": ((0, 127),),
    "blank": ((9, 9), (32, 32)),
    "cntrl": ((0, 31), (127, 127)),
    "digit": ((48, 57),),
    "graph": ((33, 126),),
    "lower": ((97, 122),),
    "print": ((32, 126),),
    "punct": ((33, 47), (58, 64), (91, 96), (123, 126)),
    "space": ((9, 13), (32, 32)),
    "upper": ((65, 90),),
    "word": ((48, 57), (65, 90), (95, 95), (97, 122)),
    "xdigit": ((48, 57), (65, 70), (97, 102)),
}
_FABER_RX_SIMPLE_ESCAPES = {"n": 10, "r": 13, "t": 9, "f": 12, "v": 11, "a": 7}
_FABER_RX_LONG_CATEGORIES = {
    "letter": "L", "casedletter": "LC", "uppercaseletter": "Lu", "lowercaseletter": "Ll",
    "titlecaseletter": "Lt", "modifierletter": "Lm", "otherletter": "Lo", "mark": "M",
    "combiningmark": "M", "nonspacingmark": "Mn", "spacingmark": "Mc", "enclosingmark": "Me",
    "number": "N", "decimalnumber": "Nd", "letternumber": "Nl", "othernumber": "No",
    "punctuation": "P", "punct": "P", "connectorpunctuation": "Pc", "dashpunctuation": "Pd",
    "openpunctuation": "Ps", "closepunctuation": "Pe", "initialpunctuation": "Pi",
    "finalpunctuation": "Pf", "otherpunctuation": "Po", "symbol": "S", "mathsymbol": "Sm",
    "currencysymbol": "Sc", "modifiersymbol": "Sk", "othersymbol": "So", "separator": "Z",
    "spaceseparator": "Zs", "lineseparator": "Zl", "paragraphseparator": "Zp", "other": "C",
    "control": "Cc", "format": "Cf", "surrogate": "Cs", "privateuse": "Co", "unassigned": "Cn",
}
_FABER_RX_COUNT = _faber_re.compile(r"\{([0-9]+)(?:(,)([0-9]*))?\}")
_FABER_RX_STATE = {"tables": {}, "categories": None, "built": {}}


class _FaberRxReject(Exception):
    def __init__(self, ident, detail):
        super().__init__(ident + ": " + detail)
        self.payload = ident + ": " + detail


def _faber_rx_table(key, text):
    found = _FABER_RX_STATE["tables"].get(key)
    if found is None:
        found = []
        prev = 0
        for pair in text.split(";"):
            if pair:
                gap, width = pair.split(",")
                lo = prev + int(gap, 16)
                prev = lo + int(width, 16)
                found.append((lo, prev))
        _FABER_RX_STATE["tables"][key] = found
    return found


def _faber_rx_norm(ranges):
    merged = []
    for lo, hi in sorted(ranges):
        if merged and lo <= merged[-1][1] + 1:
            if hi > merged[-1][1]:
                merged[-1][1] = hi
        else:
            merged.append([lo, hi])
    return [(lo, hi) for lo, hi in merged]


def _faber_rx_not(ranges):
    out = []
    at = 0
    for lo, hi in _faber_rx_norm(ranges):
        if lo > at:
            out.append((at, lo - 1))
        at = hi + 1
    if at <= _FABER_RX_MAX:
        out.append((at, _FABER_RX_MAX))
    return out


def _faber_rx_cp(cp):
    return "\\U%08x" % cp


def _faber_rx_class(ranges, negate=False):
    ranges = _faber_rx_norm(ranges)
    if not ranges:
        return "(?s:.)" if negate else "(?!)"
    body = "".join(
        _faber_rx_cp(lo) if lo == hi else _faber_rx_cp(lo) + "-" + _faber_rx_cp(hi)
        for lo, hi in ranges
    )
    return "[" + ("^" if negate else "") + body + "]"


def _faber_rx_categories():
    found = _FABER_RX_STATE["categories"]
    if found is None:
        found = {}
        category = _faber_ucd.category
        for cp in range(_FABER_RX_MAX + 1):
            if 0xD800 <= cp <= 0xDFFF:
                continue
            kind = category(chr(cp))
            spans = found.setdefault(kind, [])
            if spans and spans[-1][1] == cp - 1:
                spans[-1] = (spans[-1][0], cp)
            else:
                spans.append((cp, cp))
        _FABER_RX_STATE["categories"] = found
    return found


def _faber_rx_normalize(name):
    return name.lower().replace("_", "").replace("-", "").replace(" ", "")


def _faber_rx_property_tables():
    # The script and binary-property range tables generated from the reference
    # (regex-syntax 0.8.11, Unicode 16.0.0) and the property-name alias table.
    # Built on first use; every table is the same delta encoding as `\w \d \s`.
    if _FABER_RX_STATE.get("properties") is None:
        tables = {}
        for blob in (_FABER_RX_SCRIPT_DATA, _FABER_RX_PROPERTY_BOOL_DATA):
            for line in blob.splitlines():
                if line:
                    key, encoded = line.split("\t", 1)
                    tables[key] = _faber_rx_table("property:" + key, encoded)
        aliases = {}
        for pair in _FABER_RX_PROPERTY_ALIASES.split(";"):
            if pair:
                key, value = pair.split("=", 1)
                aliases[key] = value
        _FABER_RX_STATE["properties"] = tables
        _FABER_RX_STATE["aliases"] = aliases
    return _FABER_RX_STATE["properties"]


def _faber_rx_property(name):
    cats = _faber_rx_categories()
    norm = _faber_rx_normalize(name)
    if len(name) > 2:
        name = _FABER_RX_LONG_CATEGORIES.get(norm, name)
    if name == "LC":
        return [span for kind in ("Lu", "Ll", "Lt") for span in cats[kind]]
    if len(name) == 1 and name in "LMNPSZC":
        return [span for kind, spans in cats.items() if kind[0] == name for span in spans]
    if len(name) == 2 and name in cats:
        return list(cats[name])
    tables = _faber_rx_property_tables()
    lookup = _FABER_RX_STATE["aliases"].get(norm, norm)
    if lookup in tables:
        return list(tables[lookup])
    # Every script and binary property the reference knows is table-driven; a
    # name left over is unknown to the reference too, which reports `syntax`.
    raise _FaberRxReject("syntax", "unknown property `" + name + "`")


def _faber_rx_escape(pat, i, in_class):
    # `pat[i]` is the backslash. Returns (kind, value, next index); kind is
    # `lit` (a code point), `set` (ranges) or an assertion name.
    n = len(pat)
    if i + 1 >= n:
        raise _FaberRxReject("syntax", "incomplete escape sequence")
    c = pat[i + 1]
    j = i + 2
    if c in "0123456789" or c == "k":
        raise _FaberRxReject("backreference", "backreferences are not supported")
    if c in _FABER_RX_SIMPLE_ESCAPES:
        return "lit", _FABER_RX_SIMPLE_ESCAPES[c], j
    if c == "x":
        if j < n and pat[j] == "{":
            end = pat.find("}", j)
            digits = pat[j + 1 : end] if end > 0 else ""
            if not digits or len(digits) > 6 or any(d not in "0123456789abcdefABCDEF" for d in digits):
                raise _FaberRxReject("syntax", "invalid hexadecimal escape")
            j = end + 1
        else:
            digits = pat[j : j + 2]
            if len(digits) != 2 or any(d not in "0123456789abcdefABCDEF" for d in digits):
                raise _FaberRxReject("syntax", "invalid hexadecimal escape")
            j += 2
        cp = int(digits, 16)
        if cp > _FABER_RX_MAX or 0xD800 <= cp <= 0xDFFF:
            raise _FaberRxReject("syntax", "invalid code point escape")
        return "lit", cp, j
    if c in "dDwWsS":
        key = c.lower()
        table = {"d": _FABER_RX_D, "w": _FABER_RX_W, "s": _FABER_RX_S}[key]
        ranges = _faber_rx_table(key, table)
        return "set", (_faber_rx_not(ranges) if c.isupper() else list(ranges)), j
    if c in "pP":
        if j >= n:
            raise _FaberRxReject("syntax", "incomplete property escape")
        if pat[j] == "{":
            end = pat.find("}", j)
            if end < 0:
                raise _FaberRxReject("syntax", "unclosed property escape")
            name = pat[j + 1 : end]
            j = end + 1
        else:
            name = pat[j]
            j += 1
        negate = c == "P"
        if name.startswith("^"):
            raise _FaberRxReject("syntax", "negated property name")
        ranges = _faber_rx_property(name)
        return "set", (_faber_rx_not(ranges) if negate else list(ranges)), j
    # The reference parser accepts the next four spellings and its dialect
    # check rejects them afterwards, so a later parse error outranks them: they
    # come back as `defer` and the scan goes on.
    if not in_class and c in "AzbB":
        if c == "b" and pat.startswith(("{start", "{end"), j):
            end = pat.find("}", j)
            if end < 0:
                raise _FaberRxReject("syntax", "unclosed word boundary variant")
            return "defer", _FaberRxReject("syntax", "word boundary variants are not supported"), end + 1
        return {"A": "bos", "z": "eos", "b": "wordb", "B": "nwordb"}[c], None, j
    if c in "uU":
        braced = j < n and pat[j] == "{"
        if braced:
            end = pat.find("}", j)
            digits = pat[j + 1 : end] if end > 0 else ""
            j = end + 1
        else:
            width = 4 if c == "u" else 8
            digits = pat[j : j + width]
            j += len(digits)
            if len(digits) != width:
                digits = ""
        if not digits or any(d not in "0123456789abcdefABCDEF" for d in digits):
            raise _FaberRxReject("syntax", "invalid unicode escape")
        return "defer", _FaberRxReject("syntax", "\\u and \\U escapes are not supported"), j
    if c in "<>":
        return "defer", _FaberRxReject("syntax", "word boundary variants are not supported"), j
    if c.isascii() and not c.isalnum():
        return "lit", ord(c), j
    raise _FaberRxReject("syntax", "unrecognized escape sequence")


def _faber_rx_bracket(pat, i, flags, defers):
    # `pat[i]` is the opening bracket. Returns (python class text, next index).
    n = len(pat)
    j = i + 1
    negate = False
    if j < n and pat[j] == "^":
        negate = True
        j += 1
    items = []
    first = True
    while True:
        if flags["x"]:
            while j < n and pat[j].isspace():
                j += 1
            if j < n and pat[j] == "#":
                while j < n and pat[j] != "\n":
                    j += 1
                continue
        if j >= n:
            raise _FaberRxReject("syntax", "unclosed character class")
        c = pat[j]
        if c == "]" and not first:
            j += 1
            break
        first = False
        if pat.startswith(("&&", "--", "~~"), j):
            raise _FaberRxReject("syntax", "character class set operations are not supported")
        if c == "[":
            if not pat.startswith("[:", j):
                raise _FaberRxReject("syntax", "nested character classes are not supported")
            end = pat.find(":]", j + 2)
            name = pat[j + 2 : end] if end > 0 else ""
            flip = name.startswith("^")
            if flip:
                name = name[1:]
            if name not in _FABER_RX_POSIX:
                raise _FaberRxReject("syntax", "unknown POSIX class")
            spans = list(_FABER_RX_POSIX[name])
            items.extend(_faber_rx_not(spans) if flip else spans)
            j = end + 2
            continue
        if c == "\\":
            kind, value, j = _faber_rx_escape(pat, j, True)
            if kind == "defer":
                defers.append(value)
                continue
            if kind == "set":
                items.extend(value)
                if j + 1 < n and pat[j] == "-" and pat[j + 1] != "]":
                    raise _FaberRxReject("syntax", "a class shorthand cannot start a range")
                continue
            if kind != "lit":
                raise _FaberRxReject("syntax", "assertion inside a character class")
            lo = value
        else:
            lo = ord(c)
            j += 1
        if j + 1 < n and pat[j] == "-" and pat[j + 1] != "]":
            j += 1
            if pat[j] == "\\":
                kind, value, j = _faber_rx_escape(pat, j, True)
                if kind == "defer":
                    defers.append(value)
                    hi = lo
                elif kind != "lit":
                    raise _FaberRxReject("syntax", "invalid character class range")
                else:
                    hi = value
            elif pat[j] == "[":
                raise _FaberRxReject("syntax", "invalid character class range")
            else:
                hi = ord(pat[j])
                j += 1
            if hi < lo:
                raise _FaberRxReject("syntax", "invalid character class range")
            items.append((lo, hi))
        else:
            items.append((lo, lo))
    text = _faber_rx_class(items, negate)
    if flags["i"]:
        # `re` folds U+0130 and U+0131 onto `i`; the reference does not (the
        # simple case folding has no such pair). A class that does not name
        # them keeps them out of the fold: a positive class refuses them, a
        # negated class accepts them outright.
        if any(lo <= 0x131 and hi >= 0x130 for lo, hi in items):
            text = "(?i:" + text + ")"
        elif negate:
            text = "(?:[\\U00000130\\U00000131]|(?i:" + text + "))"
        else:
            text = "(?:(?![\\U00000130\\U00000131])(?i:" + text + "))"
    return text, j


def _faber_rx_translate(pat):
    n = len(pat)
    i = 0
    out = []
    flags = {"i": False, "m": False, "s": False, "x": False}
    stack = []
    names = set()
    last = None
    word = None
    # The reference accepts a few spellings in its parser and rejects them in
    # a later pass (`R`, `u`, `U` flags, a repetition of a repetition, a count
    # over 1000, `\\u`, word-boundary variants, nested classes): a parse error
    # anywhere in the pattern outranks them, so they wait here.
    defers = []

    def wrap(text, cased):
        # U+0130 and U+0131 have no simple fold; `re` would fold them onto `i`.
        if flags["i"] and cased and text not in ("\u0130", "\u0131"):
            return "(?i:" + text + ")"
        return text

    def word_class():
        nonlocal word
        if word is None:
            word = _faber_rx_class(_faber_rx_table("w", _FABER_RX_W))
        return word

    while i < n:
        c = pat[i]
        if flags["x"]:
            if c.isspace():
                i += 1
                continue
            if c == "#":
                while i < n and pat[i] != "\n":
                    i += 1
                continue
        if c == "(":
            if not pat.startswith("(?", i):
                stack.append(dict(flags))
                out.append("(")
                last = None
                i += 1
                continue
            if pat.startswith("(?:", i):
                stack.append(dict(flags))
                out.append("(?:")
                last = None
                i += 3
                continue
            if pat.startswith(("(?=", "(?!"), i):
                raise _FaberRxReject("lookahead", "lookahead is not supported")
            if pat.startswith(("(?<=", "(?<!"), i):
                raise _FaberRxReject("lookbehind", "lookbehind is not supported")
            if pat.startswith("(?P=", i):
                raise _FaberRxReject("backreference", "backreferences are not supported")
            if pat.startswith("(?P>", i):
                raise _FaberRxReject("recursion", "recursion is not supported")
            if pat.startswith(("(?P<", "(?<"), i):
                start = i + (4 if pat.startswith("(?P<", i) else 3)
                end = pat.find(">", start)
                name = pat[start:end] if end > 0 else ""
                if not name.isidentifier() or name in names:
                    raise _FaberRxReject("syntax", "invalid or duplicate group name")
                names.add(name)
                stack.append(dict(flags))
                out.append("(?P<" + name + ">")
                last = None
                i = end + 1
                continue
            j = i + 2
            fresh = dict(flags)
            on = True
            negated = False
            seen = False
            while True:
                if j >= n:
                    raise _FaberRxReject("syntax", "unclosed group")
                f = pat[j]
                if f in "imsx":
                    fresh[f] = on
                    seen = True
                elif f == "-":
                    if negated:
                        raise _FaberRxReject("syntax", "repeated flag negation")
                    negated = True
                    on = False
                    seen = False
                elif f in "RuU":
                    defers.append(
                        _FaberRxReject("recursion", "recursion is not supported")
                        if f == "R"
                        else _FaberRxReject("unsupported_flag", "flag `" + f + "` is not supported")
                    )
                    seen = True
                elif f == ">":
                    raise _FaberRxReject("atomic_group", "atomic groups are not supported")
                elif f == "(":
                    raise _FaberRxReject("conditional", "conditional groups are not supported")
                elif (f.isascii() and f.isdigit()) or f in "&+":
                    raise _FaberRxReject("recursion", "recursion is not supported")
                elif f.isascii() and f.isalpha():
                    raise _FaberRxReject("unsupported_flag", "flag `" + f + "` is not supported")
                elif f in ")" or f == ":":
                    if not seen:
                        raise _FaberRxReject("syntax", "empty or dangling flags")
                    if f == ")":
                        flags = fresh
                        last = None
                    else:
                        stack.append(dict(flags))
                        flags = fresh
                        out.append("(?:")
                        last = None
                    j += 1
                    break
                else:
                    raise _FaberRxReject("syntax", "unrecognized group syntax")
                j += 1
            i = j
            continue
        if c == ")":
            if not stack:
                raise _FaberRxReject("syntax", "unopened group")
            flags = stack.pop()
            out.append(")")
            last = "atom"
            i += 1
            continue
        if c == "|":
            out.append("|")
            last = None
            i += 1
            continue
        if c in "*+?" or c == "{":
            if c == "{":
                found = _FABER_RX_COUNT.match(pat, i)
                if found is None:
                    raise _FaberRxReject("syntax", "invalid counted repetition")
                low = int(found.group(1))
                high = int(found.group(3)) if found.group(3) else (None if found.group(2) else low)
                if high is not None and high < low:
                    raise _FaberRxReject("syntax", "invalid repetition count")
                if low > 1000 or (high is not None and high > 1000):
                    defers.append(_FaberRxReject("syntax", "repetition count exceeds 1000"))
                op = found.group(0)
            else:
                op = c
            if last is None:
                raise _FaberRxReject("syntax", "repetition operator missing an operand")
            if last == "quant":
                if op == "+" and not pat.startswith("+?", i):
                    defers.append(_FaberRxReject("possessive", "possessive quantifiers are not supported"))
                else:
                    defers.append(_FaberRxReject("syntax", "repetition of a repetition"))
            i += len(op)
            out.append(op)
            if i < n and pat[i] == "?":
                out.append("?")
                i += 1
            last = "quant"
            continue
        if c == ".":
            out.append("(?s:.)" if flags["s"] else "[^\\n]")
        elif c == "^":
            out.append("(?m:^)" if flags["m"] else "(?:\\A)")
        elif c == "$":
            out.append("(?m:$)" if flags["m"] else "(?:\\Z)")
        elif c == "[":
            text, i = _faber_rx_bracket(pat, i, flags, defers)
            out.append(text)
            last = "atom"
            continue
        elif c == "\\":
            kind, value, i = _faber_rx_escape(pat, i, False)
            if kind == "defer":
                defers.append(value)
            elif kind == "lit":
                ch = chr(value)
                if flags["i"] and ch in "iI":
                    out.append("[Ii]")
                else:
                    out.append(wrap(_faber_re.escape(ch), ch.lower() != ch.upper()))
            elif kind == "set":
                out.append(_faber_rx_class(value))
            elif kind == "bos":
                out.append("(?:\\A)")
            elif kind == "eos":
                out.append("(?:\\Z)")
            else:
                w = word_class()
                if kind == "wordb":
                    out.append("(?:(?<=" + w + ")(?!" + w + ")|(?<!" + w + ")(?=" + w + "))")
                else:
                    out.append("(?:(?<=" + w + ")(?=" + w + ")|(?<!" + w + ")(?!" + w + "))")
            last = "atom"
            continue
        else:
            if flags["i"] and c in "iI":
                out.append("[Ii]")
            else:
                out.append(wrap(_faber_re.escape(c), c.lower() != c.upper()))
        last = "atom"
        i += 1
    if stack:
        raise _FaberRxReject("syntax", "unclosed group")
    if defers:
        raise defers[0]
    return "".join(out)


def _faber_rx_iter(carrier, text):
    # The owned iteration rule (PIN-EMPTY): skip an empty match that starts
    # where the previous match ended, then resume one code point later.
    search = carrier.compiled.search
    size = len(text)
    pos = 0
    last = -1
    while pos <= size:
        found = search(text, pos)
        if found is None:
            return
        start, end = found.span()
        if start == end:
            if start == last:
                pos = start + 1
                continue
            pos = end + 1
        else:
            pos = end
        last = end
        yield found


class regex:
    class Regex:
        __slots__ = ("pattern", "compiled")

        def __init__(self, pattern, compiled):
            self.pattern = pattern
            self.compiled = compiled

        def __str__(self):
            return self.pattern

        __repr__ = __str__

    class Match:
        __slots__ = ("found",)

        def __init__(self, found):
            self.found = found

    @staticmethod
    def compile(pattern):
        carrier = _FABER_RX_STATE["built"].get(pattern)
        if carrier is None:
            try:
                translated = _faber_rx_translate(pattern)
                try:
                    compiled = _faber_re.compile(translated)
                except (_faber_re.error, RecursionError, OverflowError) as err:
                    raise _FaberRxReject("syntax", str(err))
            except _FaberRxReject as err:
                raise FaberError(err.payload)
            carrier = regex.Regex(pattern, compiled)
            _FABER_RX_STATE["built"][pattern] = carrier
        return carrier

    @staticmethod
    def matches(carrier, text):
        return carrier.compiled.search(text) is not None

    @staticmethod
    def find(carrier, text):
        found = carrier.compiled.search(text)
        return None if found is None else regex.Match(found)

    @staticmethod
    def find_all(carrier, text):
        return [regex.Match(found) for found in _faber_rx_iter(carrier, text)]

    @staticmethod
    def split(carrier, text):
        pieces = []
        last = 0
        for found in _faber_rx_iter(carrier, text):
            pieces.append(text[last : found.start()])
            last = found.end()
        pieces.append(text[last:])
        return pieces

    @staticmethod
    def replace(carrier, text, replacement):
        return regex.replace_with(carrier, text, lambda _found: replacement)

    @staticmethod
    def replace_with(carrier, text, replacer):
        pieces = []
        last = 0
        for found in _faber_rx_iter(carrier, text):
            pieces.append(text[last : found.start()])
            pieces.append(replacer(regex.Match(found)))
            last = found.end()
        pieces.append(text[last:])
        return "".join(pieces)

    @staticmethod
    def escape(text):
        return "".join("\\" + ch if ch in "\\.+*?()|[]{}^$#&-~" else ch for ch in text)

    @staticmethod
    def match_text(match):
        return match.found.group(0)

    @staticmethod
    def match_start(match):
        return match.found.start()

    @staticmethod
    def match_end(match):
        return match.found.end()

    @staticmethod
    def match_group(match, index):
        if index < 0 or index > match.found.re.groups:
            return None
        return match.found.group(index)

    @staticmethod
    def match_named(match, name):
        index = match.found.re.groupindex.get(name)
        return None if index is None else match.found.group(index)
