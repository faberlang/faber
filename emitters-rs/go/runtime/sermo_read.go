package rt

import (
	"errors"
	"fmt"
)

// Materializers for a conversation read into a typed value: the dynamic
// `valor`, bool, float, bytes, a list of text, and the unit drain. Each has a
// non-trapping `...Result` form (a terminal `error` frame is a `*FrameFault`,
// every other failure a plain error) and a trapping form that panics with the
// failure's text, like SermoReadText.

// sermoReadItems drains a conversation and returns its item frames' data. A
// terminal `error` frame is the returned `*FrameFault`.
func sermoReadItems(sermo *SermoSermo, what string) ([]interface{}, error) {
	if sermo == nil {
		return nil, fmt.Errorf("%s materializer has no channel", what)
	}
	var items []interface{}
	for {
		frame, ok := sermoNext(sermo)
		if !ok {
			break
		}
		switch frame.code {
		case codeItem:
			items = append(items, frame.data)
		case codeDone:
			return items, nil
		case codeError:
			return nil, &FrameFault{data: frame.data}
		case codeCancel:
			return nil, fmt.Errorf("%s materialization was cancelled", what)
		case codeByte, codeBulk:
			sermoDrainToTerminal(sermo)
			return nil, fmt.Errorf("%s materialization requires an item frame", what)
		}
	}
	return nil, fmt.Errorf("%s materialization received no terminal frame", what)
}

// sermoReadOne drains a conversation that must answer exactly one item frame.
func sermoReadOne(sermo *SermoSermo, what string) (interface{}, error) {
	items, err := sermoReadItems(sermo, what)
	if err != nil {
		return nil, err
	}
	switch len(items) {
	case 0:
		return nil, fmt.Errorf("%s materialization received no item frame", what)
	case 1:
		return items[0], nil
	default:
		return nil, fmt.Errorf("%s materialization received multiple item frames", what)
	}
}

func sermoTrap[T any](value T, err error) T {
	if err != nil {
		panic(err.Error())
	}
	return value
}

// SermoReadValueResult reads the reply as a dynamic value: no item is none,
// one item is that item, several items are the list of them.
func SermoReadValueResult(sermo *SermoSermo) (interface{}, error) {
	items, err := sermoReadItems(sermo, "value")
	if err != nil {
		return nil, err
	}
	switch len(items) {
	case 0:
		return nil, nil
	case 1:
		return items[0], nil
	default:
		return items, nil
	}
}

// SermoReadValue is SermoReadValueResult that traps on failure.
func SermoReadValue(sermo *SermoSermo) interface{} {
	return sermoTrap(SermoReadValueResult(sermo))
}

// SermoReadBoolResult reads a single bool item.
func SermoReadBoolResult(sermo *SermoSermo) (bool, error) {
	item, err := sermoReadOne(sermo, "boolean")
	if err != nil {
		return false, err
	}
	value, ok := item.(bool)
	if !ok {
		return false, errors.New("boolean materialization requires a bool frame")
	}
	return value, nil
}

// SermoReadBool is SermoReadBoolResult that traps on failure.
func SermoReadBool(sermo *SermoSermo) bool {
	return sermoTrap(SermoReadBoolResult(sermo))
}

// SermoReadFloatResult reads a single numeric item as a float.
func SermoReadFloatResult(sermo *SermoSermo) (float64, error) {
	item, err := sermoReadOne(sermo, "float")
	if err != nil {
		return 0, err
	}
	switch value := item.(type) {
	case float64:
		return value, nil
	case int64:
		return float64(value), nil
	case int:
		return float64(value), nil
	}
	return 0, errors.New("float materialization requires a numeric frame")
}

// SermoReadFloat is SermoReadFloatResult that traps on failure.
func SermoReadFloat(sermo *SermoSermo) float64 {
	return sermoTrap(SermoReadFloatResult(sermo))
}

// SermoReadBytesResult reads a single byte-buffer item.
func SermoReadBytesResult(sermo *SermoSermo) ([]byte, error) {
	item, err := sermoReadOne(sermo, "bytes")
	if err != nil {
		return nil, err
	}
	value, ok := item.([]byte)
	if !ok {
		return nil, errors.New("byte materialization requires a byte frame")
	}
	return value, nil
}

// SermoReadBytes is SermoReadBytesResult that traps on failure.
func SermoReadBytes(sermo *SermoSermo) []byte {
	return sermoTrap(SermoReadBytesResult(sermo))
}

// SermoReadStringsResult reads every item as text: the list of them, empty for
// a reply with no items.
func SermoReadStringsResult(sermo *SermoSermo) ([]string, error) {
	items, err := sermoReadItems(sermo, "text list")
	if err != nil {
		return nil, err
	}
	out := make([]string, 0, len(items))
	for _, item := range items {
		switch value := item.(type) {
		case string:
			out = append(out, value)
		case []string:
			out = append(out, value...)
		case []interface{}:
			for _, element := range value {
				text, ok := element.(string)
				if !ok {
					return nil, errors.New("text list materialization requires text frames")
				}
				out = append(out, text)
			}
		default:
			return nil, errors.New("text list materialization requires text frames")
		}
	}
	return out, nil
}

// SermoReadStrings is SermoReadStringsResult that traps on failure.
func SermoReadStrings(sermo *SermoSermo) []string {
	return sermoTrap(SermoReadStringsResult(sermo))
}

// SermoDrainResult drains a conversation that answers no value; a failure is
// the returned error instead of a trap.
func SermoDrainResult(sermo *SermoSermo) error {
	_, err := sermoReadItems(sermo, "unit")
	return err
}

// SermoReadAsResult reads the reply into the type parameter T: text, a list of
// text, a byte buffer, bool, float or the dynamic value, chosen by T. Any other
// T is an error. The failure is the returned error, as in the typed readers.
func SermoReadAsResult[T any](sermo *SermoSermo) (T, error) {
	var zero T
	var read interface{}
	var err error
	switch any(zero).(type) {
	case string:
		read, err = sermoReadText(sermo)
	case []string:
		read, err = SermoReadStringsResult(sermo)
	case []byte:
		read, err = SermoReadBytesResult(sermo)
	case bool:
		read, err = SermoReadBoolResult(sermo)
	case float64:
		read, err = SermoReadFloatResult(sermo)
	case nil:
		// T is an interface type: the dynamic value.
		read, err = SermoReadValueResult(sermo)
	default:
		return zero, fmt.Errorf("channel materialization has no reader for %T", zero)
	}
	if err != nil {
		return zero, err
	}
	if read == nil {
		return zero, nil
	}
	value, ok := read.(T)
	if !ok {
		return zero, fmt.Errorf("channel materialization read %T, not %T", read, zero)
	}
	return value, nil
}

// SermoReadAs is SermoReadAsResult that traps on failure.
func SermoReadAs[T any](sermo *SermoSermo) T {
	return sermoTrap(SermoReadAsResult[T](sermo))
}
