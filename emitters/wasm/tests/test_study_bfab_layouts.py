#!/usr/bin/env python3
"""Unit tests for `study_bfab_layouts.py` (BFAB H1 layout study harness)."""

from __future__ import annotations

import math
import pathlib
import struct
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import study_bfab_layouts as study  # noqa: E402


class SexpSemanticsTest(unittest.TestCase):
    def test_parses_all_handroll_atom_kinds_and_round_trips_compact(self) -> None:
        nan_bits = 0x7FF8000000001234
        src = (
            '(unit "hi\\n\\t\\"\\\\\\x41" |bar sym| |123| '
            "0 31 32 18446744073709551615 "
            "+0 +1 -1 -170141183460469231731687303715884105728 "
            "170141183460469231731687303715884105727 "
            f"0.0 -0.0 1.5e-3 +inf.0 -inf.0 +nan.0x{nan_bits:016x} "
            "#true #false #t #f #nil () -nan.0 .5 1e)"
        ).encode("utf-8")

        tree = study.parse_sexp_tree(src)
        self.assertEqual(tree.kind, "list")
        items = tree.value
        expected_kinds = [
            ("sym", "unit"),
            ("str", 'hi\n\t"\\A'),
            ("qsym", "bar sym"),
            ("qsym", "123"),
            ("uint", 0),
            ("uint", 31),
            ("uint", 32),
            ("uint", (1 << 64) - 1),
            ("int", 0),
            ("int", 1),
            ("int", -1),
            ("int", -(1 << 127)),
            ("int", (1 << 127) - 1),
            ("float", struct.unpack("<Q", struct.pack("<d", 0.0))[0]),
            ("float", struct.unpack("<Q", struct.pack("<d", -0.0))[0]),
            ("float", struct.unpack("<Q", struct.pack("<d", 1.5e-3))[0]),
            ("float", struct.unpack("<Q", struct.pack("<d", math.inf))[0]),
            ("float", struct.unpack("<Q", struct.pack("<d", -math.inf))[0]),
            ("float", nan_bits),
            ("bool", True),
            ("bool", False),
            ("sbool", True),
            ("sbool", False),
            ("nil", None),
            ("list", []),
            ("sym", "-nan.0"),
            ("sym", ".5"),
            ("sym", "1e"),
        ]
        self.assertEqual([(n.kind, n.value) for n in items], expected_kinds)

        compact = study.encode_compact_text(tree)
        reparsed = study.parse_sexp_tree(compact)
        self.assertTrue(tree.semantic_eq(reparsed))

    def test_rejects_malformed_inputs(self) -> None:
        bad = [
            b"",
            b"(unterminated",
            b")",
            b"(a b) trailing",
            b"(#bogus)",
            b'("raw\nnewline")',
            b'("bad \\q escape")',
            b"170141183460469231731687303715884105728",  # > i128::MAX
            b"-170141183460469231731687303715884105729",  # < i128::MIN
            b"1e9999",  # overflows f64 to inf
        ]
        for case in bad:
            with self.assertRaises(ValueError, msg=f"should reject {case!r}"):
                study.parse_sexp_tree(case)

    def test_split_hir_section_preserves_envelope(self) -> None:
        doc = b'+++ toml\nschema = 168\n\n+++ sexp hir\n(unit (id 1))\n'
        prefix, payload, suffix = study.split_hir_section(doc)
        self.assertEqual(prefix, b'+++ toml\nschema = 168\n\n+++ sexp hir\n')
        self.assertEqual(payload, b"(unit (id 1))\n")
        self.assertEqual(suffix, b"")
        self.assertEqual(prefix + payload + suffix, doc)


class VarintAndCodecRoundTripTest(unittest.TestCase):
    def test_uleb128_and_sleb128_round_trip(self) -> None:
        u_vals = [0, 1, 127, 128, 16383, 16384, (1 << 29) - 1, (1 << 64) - 1]
        for v in u_vals:
            buf = bytearray()
            study.encode_uleb128(v, buf)
            self.assertEqual(len(buf), study.uleb128_len(v))
            got, end = study.decode_uleb128(buf, 0)
            self.assertEqual((got, end), (v, len(buf)))

        s_vals = [0, 1, -1, 63, -64, 64, -65, 8191, -8192, -(1 << 127), (1 << 127) - 1]
        for v in s_vals:
            buf = bytearray()
            study.encode_sleb128(v, buf)
            self.assertEqual(len(buf), study.sleb128_len(v))
            got, end = study.decode_sleb128(buf, 0)
            self.assertEqual((got, end), (v, len(buf)))

    def test_all_binary_codecs_round_trip_and_match_accounting(self) -> None:
        # Include >31 arity list, wide ints, floats (incl -0.0 and NaN payload), quoted symbols,
        # bools, short bools, nil, and nested `(span ...)` subtrees.
        many_args = " ".join(str(i) for i in range(40))
        payload = (
            "(unit "
            '(header (name "demo") (span (file "a.fab") (lo 1) (hi 9))) '
            f"(big {many_args}) "
            "(atoms |a b| +0 -500 536870912 18446744073709551615 "
            "-170141183460469231731687303715884105728 "
            "170141183460469231731687303715884105727 "
            "-0.0 +nan.0x7ff8000000000042 +inf.0 #true #false #t #f #nil) "
            "(defs (fn (id 1) (span (lo 10) (hi 20))) (fn (id 2) (span (lo 21) (hi 30)))))"
        ).encode("utf-8")
        doc = b"+++ toml\nschema = 168\n\n+++ sexp hir\n" + payload + b"\n"

        tree = study.parse_sexp_tree(payload)
        sym_counts, other = study._collect_strings_from_tree(tree)
        strings, s2i, str_table_bytes = study.build_string_table(sym_counts, other)

        # String section round-trip and exact byte length
        str_sec = study.encode_string_section(strings)
        self.assertEqual(len(str_sec), str_table_bytes)
        self.assertEqual(study.decode_string_section(str_sec, len(strings)), strings)

        # Packed tokens (without & with seek index)
        packed, idx_bytes = study.encode_packed_tokens(tree, s2i, with_item_index=True)
        self.assertTrue(study.decode_packed_tokens(packed, strings).semantic_eq(tree))

        # Fixed 4B
        f4 = study.encode_fixed4(tree, s2i)
        self.assertTrue(study.decode_fixed4(f4, strings).semantic_eq(tree))

        # Fixed 8B
        f8 = study.encode_fixed8(tree, s2i)
        self.assertTrue(study.decode_fixed8(f8, strings).semantic_eq(tree))

        # Verify streaming analyzer's exact byte formula matches REAL encoded byte lengths!
        ds = study.analyze_document_streaming("demo.fab", doc, pretty_payload_bytes=len(payload) + 123)
        table = study.compute_layout_table([ds], package_json_bytes=200)
        by_key = {row["key"]: row for row in table["layouts"]}

        self.assertEqual(by_key["packed_per_doc"]["string_table_bytes"], len(str_sec))
        self.assertEqual(by_key["packed_per_doc"]["stream_or_nodes_bytes"], len(packed))
        self.assertEqual(by_key["packed_per_doc_idx"]["seek_index_bytes"], len(idx_bytes))

        self.assertEqual(by_key["fixed4_per_doc"]["stream_or_nodes_bytes"], len(f4.nodes))
        self.assertEqual(by_key["fixed4_per_doc"]["child_index_bytes"], len(f4.list_first) + len(f4.kids))
        self.assertEqual(
            by_key["fixed4_per_doc"]["wide_pool_bytes"],
            len(f4.wide_kinds) + len(f4.wide_offsets) + len(f4.wide_data),
        )

        self.assertEqual(by_key["fixed8_per_doc"]["stream_or_nodes_bytes"], len(f8.nodes))
        self.assertEqual(by_key["fixed8_per_doc"]["wide_pool_bytes"], len(f8.wide8) + len(f8.wide16))

        # Scan counters agree across all encodings
        c = study._scan_compact_text_count(payload)
        p = study._scan_packed_tokens_count(packed)
        s4 = study._scan_fixed4_count(f4.nodes)
        s8 = study._scan_fixed8_count(f8.nodes)
        self.assertEqual(c, p)
        self.assertEqual(p, s4)
        self.assertEqual(s4, s8)
        self.assertEqual(sum(c), ds.total_nodes)

        # Span stats detected all 3 nested `(span ...)` subtrees (not root) and exact total nodes (11 + 8 + 8 = 27)
        self.assertEqual(ds.span_subtrees, 3)
        self.assertEqual(ds.span_descendant_nodes, 27)
        vis_c, sk_c = study._scan_compact_skip_spans(payload)
        vis_8, sk_8 = study._scan_fixed8_skip_spans(f8.nodes, s2i["span"])
        self.assertEqual(sk_c, 3)
        self.assertEqual(sk_8, 3)
        self.assertEqual(vis_c, vis_8)

    def test_shared_string_table_deduplicates_across_documents(self) -> None:
        doc_a = b'+++ sexp hir\n(unit (fn "shared") (sym alpha) (sym beta))\n'
        doc_b = b'+++ sexp hir\n(unit (fn "shared") (sym alpha) (sym gamma))\n'
        da = study.analyze_document_streaming("a.fab", doc_a, pretty_payload_bytes=80)
        db = study.analyze_document_streaming("b.fab", doc_b, pretty_payload_bytes=80)
        table = study.compute_layout_table([da, db], package_json_bytes=120)
        st = table["strings"]
        self.assertEqual(st["per_doc_unique_sum"], 12)  # 6 + 6
        self.assertEqual(st["shared_unique"], 7)  # unit, fn, shared, sym, alpha, beta, gamma
        by_key = {row["key"]: row for row in table["layouts"]}
        self.assertLess(by_key["packed_shared"]["string_table_bytes"], by_key["packed_per_doc"]["string_table_bytes"])


if __name__ == "__main__":
    unittest.main()
