package rt

import (
	"fmt"
	"math/big"
	"reflect"
	"strconv"
	"strings"
)

// Composite map keys for generated Go programs (codegen-readability T1-G8,
// D3.2): Go tuples ride `[]any`, which is not comparable, so a tuple-keyed map
// stores the parts as a `[N]any` array (comparable when every part is) and
// hands them back as `[]any`.
//
// An `inf` part is a `*big.Int`, which Go compares by pointer, so two equal
// values with distinct allocations would be distinct keys. Inside a composite
// key it rides its canonical decimal string (`InfPart`, the runner's
// structural keying) and `TupleParts` turns it back into a `*big.Int`.

// TupleGenusKey turns a pointer-carried Go genus into a value-based map key.
// The encoding walks hashable fields by value, including nested genus pointers;
// it does not use pointer addresses as part of equality.
func TupleGenusKey(value any) string {
	var key strings.Builder
	writeGenusKeyValue(&key, reflect.ValueOf(value), make(map[uintptr]int))
	return key.String()
}

func writeGenusKeyValue(key *strings.Builder, value reflect.Value, active map[uintptr]int) {
	if !value.IsValid() {
		key.WriteString("nil;")
		return
	}
	if value.Kind() == reflect.Interface {
		if value.IsNil() {
			key.WriteString("interface:nil;")
			return
		}
		key.WriteString("interface:")
		writeGenusKeyValue(key, value.Elem(), active)
		return
	}
	key.WriteString(value.Type().String())
	key.WriteByte(':')
	switch value.Kind() {
	case reflect.Pointer:
		if value.IsNil() {
			key.WriteString("nil;")
			return
		}
		pointer := value.Pointer()
		if depth, exists := active[pointer]; exists {
			key.WriteString("cycle:")
			key.WriteString(strconv.Itoa(depth))
			key.WriteByte(';')
			return
		}
		active[pointer] = len(active)
		writeGenusKeyValue(key, value.Elem(), active)
		delete(active, pointer)
	case reflect.Struct:
		// Runtime value types such as time.Time contain unexported fields;
		// their GoString form is the stable representation available here.
		for index := 0; index < value.NumField(); index++ {
			if !value.Type().Field(index).IsExported() {
				key.WriteString(fmt.Sprintf("%#v", value.Interface()))
				key.WriteByte(';')
				return
			}
		}
		key.WriteByte('{')
		for index := 0; index < value.NumField(); index++ {
			field := value.Type().Field(index)
			if isRecordFieldOrder(field) {
				continue
			}
			key.WriteString(strconv.Quote(field.Name))
			key.WriteByte('=')
			writeGenusKeyValue(key, value.Field(index), active)
		}
		key.WriteString("};")
	case reflect.Array, reflect.Slice:
		if value.Kind() == reflect.Slice && value.IsNil() {
			key.WriteString("nil;")
			return
		}
		key.WriteByte('[')
		key.WriteString(strconv.Itoa(value.Len()))
		key.WriteByte(':')
		for index := 0; index < value.Len(); index++ {
			writeGenusKeyValue(key, value.Index(index), active)
		}
		key.WriteString("]; ")
	case reflect.String:
		key.WriteString(strconv.Quote(value.String()))
		key.WriteByte(';')
	case reflect.Bool:
		key.WriteString(strconv.FormatBool(value.Bool()))
		key.WriteByte(';')
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		key.WriteString(strconv.FormatInt(value.Int(), 10))
		key.WriteByte(';')
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		key.WriteString(strconv.FormatUint(value.Uint(), 10))
		key.WriteByte(';')
	case reflect.Float32, reflect.Float64:
		key.WriteString(strconv.FormatFloat(value.Float(), 'g', -1, value.Type().Bits()))
		key.WriteByte(';')
	default:
		key.WriteString(fmt.Sprintf("%#v", value.Interface()))
		key.WriteByte(';')
	}
}

// withoutRecordOrdo clears an anonymous record part's display order, so a
// record inside a composite key hashes and compares by its fields alone.
func withoutRecordOrdo(part any) any {
	value := reflect.ValueOf(part)
	if !value.IsValid() || value.Kind() != reflect.Struct {
		return part
	}
	ordo := -1
	for i := 0; i < value.NumField(); i++ {
		if isRecordFieldOrder(value.Type().Field(i)) {
			ordo = i
		}
	}
	if ordo < 0 || value.Field(ordo).String() == "" {
		return part
	}
	cleared := reflect.New(value.Type()).Elem()
	cleared.Set(value)
	cleared.Field(ordo).SetString("")
	return cleared.Interface()
}

// TupleKey turns a tuple carrier (`[]any`) into a comparable map key.
func TupleKey(tuple any) any {
	parts := tuple.([]any)
	key := reflect.New(reflect.ArrayOf(len(parts), reflect.TypeOf((*any)(nil)).Elem())).Elem()
	for i, part := range parts {
		if n, ok := part.(*big.Int); ok {
			part = InfPart(InfKey(n))
		}
		part = withoutRecordOrdo(part)
		key.Index(i).Set(reflect.ValueOf(&part).Elem())
	}
	return key.Interface()
}

// TupleParts turns a composite map key back into its tuple carrier.
func TupleParts(key any) []any {
	value := reflect.ValueOf(key)
	parts := make([]any, value.Len())
	for i := range parts {
		parts[i] = value.Index(i).Interface()
		if k, ok := parts[i].(InfPart); ok {
			parts[i] = InfFromKey(string(k))
		}
	}
	return parts
}
