package rt

import (
	"math"
	"math/big"
	"reflect"
)

// The ordering-contract helpers for generated Go programs
// (codegen-readability T1-G8, D1.4).
//
// `OrderOrder` calls a genus's own `Compare` (pointer receiver) and falls back
// to `OrderCompare` for built-ins. `OrderCompare` orders integers by value,
// floats by IEEE 754 totalOrder (operator default F2), strings by byte order
// (UTF-8 byte order is code-point order, D1.6), tuples lexicographically, an
// `inf` (`*big.Int`) by value, and any other value through its `Compare`
// method.

// OrderOrder is the generic ordering-contract entry for a bounded `T`.
func OrderOrder[T any](a T, b T) int {
	// A genus is carried as `*Name`, so `T` is the pointer type and `a`
	// already holds the `Compare(T)` method.
	if o, ok := any(a).(interface{ Compare(T) int }); ok {
		return o.Compare(b)
	}
	if o, ok := any(&a).(interface{ Compare(T) int }); ok {
		return o.Compare(b)
	}
	return OrderCompare(any(a), any(b))
}

func compareFloat(a float64, b float64) int {
	x := int64(math.Float64bits(a))
	y := int64(math.Float64bits(b))
	x ^= int64(uint64(x>>63) >> 1)
	y ^= int64(uint64(y>>63) >> 1)
	if x < y {
		return -1
	}
	if x > y {
		return 1
	}
	return 0
}

// OrderFloatLess is the "sorts before" test of the float total order: negative
// NaN, -inf, negative values, -0, +0, positive values, +inf, positive NaN.
// A plain `<` leaves NaN unordered and -0 equal to +0, which makes a sort of
// floats depend on the algorithm.
func OrderFloatLess(a float64, b float64) bool {
	return compareFloat(a, b) < 0
}

// OrderCompare is the built-in and tuple three-way compare.
func OrderCompare(a any, b any) int {
	switch x := a.(type) {
	case float64:
		return compareFloat(x, b.(float64))
	case float32:
		return compareFloat(float64(x), float64(b.(float32)))
	case *big.Int:
		return InfCmp(x, b.(*big.Int))
	case []any:
		y := b.([]any)
		for i := range x {
			if c := OrderCompare(x[i], y[i]); c != 0 {
				return c
			}
		}
		return 0
	}
	va, vb := reflect.ValueOf(a), reflect.ValueOf(b)
	switch va.Kind() {
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		x, y := va.Int(), vb.Int()
		if x < y {
			return -1
		}
		if x > y {
			return 1
		}
		return 0
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		x, y := va.Uint(), vb.Uint()
		if x < y {
			return -1
		}
		if x > y {
			return 1
		}
		return 0
	case reflect.String:
		x, y := va.String(), vb.String()
		if x < y {
			return -1
		}
		if x > y {
			return 1
		}
		return 0
	}
	if va.Kind() == reflect.Ptr {
		// A genus pointer carries its own method set.
		return int(va.MethodByName("Compare").Call([]reflect.Value{vb})[0].Int())
	}
	pa := reflect.New(va.Type())
	pa.Elem().Set(va)
	return int(pa.MethodByName("Compare").Call([]reflect.Value{vb})[0].Int())
}

// OrderEqual is the structural equality every type has (`≡` / `≢`): are these
// the same value. A genus is carried as `*Name`, so Go's own `==` answers by
// identity; this compares field by field in declaration order, recursing
// through nested genus, lists, maps, sets, tuples (`[]any`) and optionals.
// Two nil pointers are equal, one nil is not; a nil and an empty collection
// are equal (both are the empty value); an `inf` (`*big.Int`) compares by
// value; floats compare by IEEE `==`.
func OrderEqual(a any, b any) bool {
	return orderEqualValue(reflect.ValueOf(a), reflect.ValueOf(b))
}

func orderEqualValue(a reflect.Value, b reflect.Value) bool {
	if !a.IsValid() || !b.IsValid() {
		return !a.IsValid() && !b.IsValid()
	}
	if a.Type() != b.Type() {
		return false
	}
	if a.Type() == reflect.TypeOf((*big.Int)(nil)) {
		x, y := a.Interface().(*big.Int), b.Interface().(*big.Int)
		if x == nil || y == nil {
			return x == nil && y == nil
		}
		return x.Cmp(y) == 0
	}
	switch a.Kind() {
	case reflect.Ptr:
		if a.IsNil() || b.IsNil() {
			return a.IsNil() && b.IsNil()
		}
		if a.Pointer() == b.Pointer() {
			return true
		}
		return orderEqualValue(a.Elem(), b.Elem())
	case reflect.Interface:
		if a.IsNil() || b.IsNil() {
			return a.IsNil() && b.IsNil()
		}
		return orderEqualValue(a.Elem(), b.Elem())
	case reflect.Struct:
		for i := 0; i < a.NumField(); i++ {
			// An anonymous record's display order is metadata, not value.
			if isRecordFieldOrder(a.Type().Field(i)) {
				continue
			}
			if !orderEqualValue(a.Field(i), b.Field(i)) {
				return false
			}
		}
		return true
	case reflect.Slice, reflect.Array:
		if a.Len() != b.Len() {
			return false
		}
		for i := 0; i < a.Len(); i++ {
			if !orderEqualValue(a.Index(i), b.Index(i)) {
				return false
			}
		}
		return true
	case reflect.Map:
		if a.Len() != b.Len() {
			return false
		}
		iter := a.MapRange()
		for iter.Next() {
			other := b.MapIndex(iter.Key())
			if !other.IsValid() || !orderEqualValue(iter.Value(), other) {
				return false
			}
		}
		return true
	case reflect.Func:
		return a.IsNil() && b.IsNil()
	default:
		return a.Interface() == b.Interface()
	}
}
