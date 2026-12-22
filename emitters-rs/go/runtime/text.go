package rt

import (
	"errors"
	"math"
	"strconv"
	"strings"
	"unicode"
)

// TextSplit is `text.split(separator)`. Every piece between separators is
// kept, and an empty separator yields an empty piece before and after every
// character (`"abc"` gives `"", "a", "b", "c", ""`), the way the MIR runner
// splits; Go's strings.Split cuts an empty separator into characters only.
func TextSplit(text, separator string) []string {
	if separator != "" {
		return strings.Split(text, separator)
	}
	pieces := []string{""}
	for _, char := range text {
		pieces = append(pieces, string(char))
	}
	return append(pieces, "")
}

// TextUpper is `text.uppercase()` under the full Unicode case mapping: `ß`
// becomes `SS` and `ŉ` becomes `ʼN`, which strings.ToUpper (simple mapping)
// leaves alone.
func TextUpper(text string) string {
	var out strings.Builder
	out.Grow(len(text))
	for _, char := range text {
		if full, ok := textUpperMulti[char]; ok {
			out.WriteString(full)
		} else if one, ok := textUpperDelta[char]; ok {
			out.WriteRune(one)
		} else {
			out.WriteRune(unicode.ToUpper(char))
		}
	}
	return out.String()
}

// TextLower is `text.lowercase()` under the full Unicode case mapping: `İ`
// becomes `i̇`, and a capital sigma that ends a word (a cased letter before
// it, none after it, ignoring case-ignorable marks and apostrophes) becomes
// the final form `ς`, where strings.ToLower gives `σ`.
func TextLower(text string) string {
	var out strings.Builder
	out.Grow(len(text))
	chars := []rune(text)
	for at, char := range chars {
		switch full, many := textLowerMulti[char]; {
		case many:
			out.WriteString(full)
		case char == 'Σ':
			if sigmaEndsWord(chars, at) {
				out.WriteRune('ς')
			} else {
				out.WriteRune('σ')
			}
		default:
			if one, ok := textLowerDelta[char]; ok {
				out.WriteRune(one)
			} else {
				out.WriteRune(unicode.ToLower(char))
			}
		}
	}
	return out.String()
}

// sigmaEndsWord is the Final_Sigma condition at chars[at]: a cased letter
// precedes it and none follows it, skipping case-ignorable characters on
// both sides.
func sigmaEndsWord(chars []rune, at int) bool {
	before := false
	for i := at - 1; i >= 0; i-- {
		if inRanges(textCaseIgnorable, chars[i]) {
			continue
		}
		before = inRanges(textCased, chars[i])
		break
	}
	if !before {
		return false
	}
	for i := at + 1; i < len(chars); i++ {
		if inRanges(textCaseIgnorable, chars[i]) {
			continue
		}
		return !inRanges(textCased, chars[i])
	}
	return true
}

func inRanges(ranges [][2]rune, char rune) bool {
	low, high := 0, len(ranges)
	for low < high {
		mid := (low + high) / 2
		switch {
		case char < ranges[mid][0]:
			high = mid
		case char > ranges[mid][1]:
			low = mid + 1
		default:
			return true
		}
	}
	return false
}

// TextParseFloat parses `text` the way the runner does: an optional sign
// then either `inf`, `infinity` or `nan` in any case, or decimal digits with
// an optional fraction and exponent (`5.`, `.5`, `1e+5`). Underscores, hex
// floats, spaces and a bare exponent are errors, where strconv.ParseFloat
// accepts the first two. A literal beyond the range of the type is not an
// error: it is the infinity of its sign, as in IEEE parsing.
func TextParseFloat(text string, bits int) (float64, error) {
	if !floatGrammar(text) {
		return 0, strconv.ErrSyntax
	}
	if strings.EqualFold(strings.TrimLeft(text, "+-"), "nan") {
		// strconv takes `nan` only without a sign.
		return math.NaN(), nil
	}
	value, err := strconv.ParseFloat(text, bits)
	if errors.Is(err, strconv.ErrRange) {
		return value, nil
	}
	return value, err
}

// floatGrammar reports whether text is a decimal float literal.
func floatGrammar(text string) bool {
	rest := text
	if rest != "" && (rest[0] == '+' || rest[0] == '-') {
		rest = rest[1:]
	}
	switch strings.ToLower(rest) {
	case "inf", "infinity", "nan":
		return true
	}
	digits := func() int {
		n := 0
		for n < len(rest) && rest[n] >= '0' && rest[n] <= '9' {
			n++
		}
		rest = rest[n:]
		return n
	}
	whole := digits()
	fraction := 0
	if rest != "" && rest[0] == '.' {
		rest = rest[1:]
		fraction = digits()
	}
	if whole+fraction == 0 {
		return false
	}
	if rest != "" && (rest[0] == 'e' || rest[0] == 'E') {
		rest = rest[1:]
		if rest != "" && (rest[0] == '+' || rest[0] == '-') {
			rest = rest[1:]
		}
		if digits() == 0 {
			return false
		}
	}
	return rest == ""
}

// TextFloat is `float ↦ string`: the shortest digits that read back, in plain
// notation at every magnitude (`1e21` is `1000000000000000000000`), the
// infinities as `inf` and `-inf`. A 64-bit float has no `.0` marker; a
// narrower one renders as `print` does and keeps it (`2.0`), the runner's rule
// for a declared narrow float. fmt.Sprint switches to an exponent form past
// `1e21` and below `1e-4`.
func TextFloat(value float64, bits int) string {
	switch {
	case math.IsNaN(value):
		return "NaN"
	case math.IsInf(value, 1):
		return "inf"
	case math.IsInf(value, -1):
		return "-inf"
	}
	text := strconv.FormatFloat(value, 'f', -1, bits)
	if bits != 64 && !strings.Contains(text, ".") {
		return text + ".0"
	}
	return text
}
