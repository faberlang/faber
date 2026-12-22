package rt

// ValorStruct is the valor-to-struct decoder shell (codegen-readability
// T1-G8); field extraction is supplied by the per-site decode callback.
func ValorStruct[T any](src any, decode func(map[string]any) T) (T, bool) {
	if v, ok := src.(T); ok {
		return v, true
	}
	m, ok := src.(map[string]any)
	if !ok {
		var zero T
		return zero, false
	}
	return decode(m), true
}

// ValorNumerus is `valor ↦ numerus`: every integer carrier that fits the
// Go `int` reads exactly; text and every other dynamic value fail.
func ValorNumerus(v any) (int, bool) {
	parsed, ok := InfFromValor(v)
	if !ok || !parsed.IsInt64() {
		return 0, false
	}
	value := parsed.Int64()
	if int64(int(value)) != value {
		return 0, false
	}
	return int(value), true
}
