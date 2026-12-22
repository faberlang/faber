package rt

import (
	"math"
	"testing"
)

func TestTextSplitKeepsEmptyPiecesAroundAnEmptySeparator(t *testing.T) {
	cases := []struct {
		text, sep string
		want      []string
	}{
		{"abc", "", []string{"", "a", "b", "c", ""}},
		{"", "", []string{"", ""}},
		{"日本", "", []string{"", "日", "本", ""}},
		{"a,,b,", ",", []string{"a", "", "b", ""}},
		{"", ",", []string{""}},
	}
	for _, c := range cases {
		got := TextSplit(c.text, c.sep)
		if len(got) != len(c.want) {
			t.Fatalf("TextSplit(%q, %q) = %q, want %q", c.text, c.sep, got, c.want)
		}
		for i := range got {
			if got[i] != c.want[i] {
				t.Fatalf("TextSplit(%q, %q) = %q, want %q", c.text, c.sep, got, c.want)
			}
		}
	}
}

func TestTextCaseMappingIsTheFullMapping(t *testing.T) {
	upper := map[string]string{
		"straße": "STRASSE",
		"ǆ ŉ ﬁ":  "Ǆ ʼN FI",
		"héllo":  "HÉLLO",
		"ﬃ":      "FFI",
		"ᾳ":      "ΑΙ",
	}
	for in, want := range upper {
		if got := TextUpper(in); got != want {
			t.Errorf("TextUpper(%q) = %q, want %q", in, got, want)
		}
	}
	lower := map[string]string{
		"İstanbul":   "i̇stanbul",
		"ΟΔΟΣ ΣΟΦΟΣ": "οδος σοφος",
		"Σ":          "σ",
		"AΣ":         "aς",
		"AΣB":        "aσb",
		"A.Σ":        "a.ς",
		"ΑΣ.Β":       "ασ.β",
		"ΑΣ.":        "ας.",
		"HÉLLO":      "héllo",
	}
	for in, want := range lower {
		if got := TextLower(in); got != want {
			t.Errorf("TextLower(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestTextParseFloatFollowsTheRunnerGrammar(t *testing.T) {
	ok := map[string]float64{"1.5": 1.5, ".5": 0.5, "5.": 5, "+.5": 0.5, "1e+5": 1e5, "-1.5E2": -150, "00.5": 0.5}
	for in, want := range ok {
		got, err := TextParseFloat(in, 64)
		if err != nil || got != want {
			t.Errorf("TextParseFloat(%q) = %v, %v; want %v", in, got, err, want)
		}
	}
	for _, in := range []string{"", ".", "+", "e5", ".e3", "1e", "1e+", "1_0", "0x1p3", "0x10", " 1", "1 ", "1.5.5", "infinit", "nan(1)", "1,5", "1f"} {
		if _, err := TextParseFloat(in, 64); err == nil {
			t.Errorf("TextParseFloat(%q) parsed, want an error", in)
		}
	}
	if got, err := TextParseFloat("1e400", 64); err != nil || !math.IsInf(got, 1) {
		t.Errorf("TextParseFloat(1e400) = %v, %v; want +Inf", got, err)
	}
	if got, err := TextParseFloat("-1e400", 64); err != nil || !math.IsInf(got, -1) {
		t.Errorf("TextParseFloat(-1e400) = %v, %v; want -Inf", got, err)
	}
	if got, err := TextParseFloat("InFiNiTy", 64); err != nil || !math.IsInf(got, 1) {
		t.Errorf("TextParseFloat(InFiNiTy) = %v, %v; want +Inf", got, err)
	}
	if got, err := TextParseFloat("-nan", 64); err != nil || !math.IsNaN(got) {
		t.Errorf("TextParseFloat(-nan) = %v, %v; want NaN", got, err)
	}
}

func TestTextFloatIsPlainAtEveryMagnitude(t *testing.T) {
	cases := []struct {
		value float64
		bits  int
		want  string
	}{
		{1, 64, "1"},
		{2.5, 64, "2.5"},
		{1e21, 64, "1000000000000000000000"},
		{1e-7, 64, "0.0000001"},
		{123456789.125, 64, "123456789.125"},
		{math.Copysign(0, -1), 64, "-0"},
		{math.Inf(1), 64, "inf"},
		{math.Inf(-1), 64, "-inf"},
		{math.NaN(), 64, "NaN"},
		{float64(float32(0.1)), 32, "0.1"},
		{2, 32, "2.0"},
		{1e10, 32, "10000000000.0"},
	}
	for _, c := range cases {
		if got := TextFloat(c.value, c.bits); got != c.want {
			t.Errorf("TextFloat(%v, %d) = %q, want %q", c.value, c.bits, got, c.want)
		}
	}
}
