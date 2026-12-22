package rt

import (
	"fmt"
	"math"
	"strings"
)

// FloorMod32 and FloorMod64 implement Faber's floor remainder for matrix
// cell lifts. Go's math.Mod is truncating, so a nonzero remainder with a sign
// unlike the divisor is corrected by one divisor.
func FloorMod32(a, b float32) float32 {
	r := float32(math.Mod(float64(a), float64(b)))
	if r != 0 && (r < 0) != (b < 0) {
		r += b
	}
	return r
}

func FloorMod64(a, b float64) float64 {
	r := math.Mod(a, b)
	if r != 0 && (r < 0) != (b < 0) {
		r += b
	}
	return r
}

// MatrixMatrix is a row-major matrix value. Generated value-copy boundaries
// call Duplicata so the backing slice is copied along with the dimensions.
type MatrixMatrix[T any] struct {
	Data       []T
	Rows, Cols int
}

// String is the row-oriented Faber display form rather than Go's carrier
// struct representation.
func (m MatrixMatrix[T]) String() string {
	var out strings.Builder
	out.WriteByte('[')
	for row := 0; row < m.Rows; row++ {
		if row != 0 {
			out.WriteString(", ")
		}
		out.WriteByte('[')
		for col := 0; col < m.Cols; col++ {
			if col != 0 {
				out.WriteString(", ")
			}
			value := any(m.Data[row*m.Cols+col])
			switch v := value.(type) {
			case float32:
				out.WriteString(FormatFloat(float64(v), 32, FormatSpec{Precision: -1}))
			case float64:
				out.WriteString(FormatFloat(v, 64, FormatSpec{Precision: -1}))
			default:
				out.WriteString(fmt.Sprint(value))
			}
		}
		out.WriteByte(']')
	}
	out.WriteByte(']')
	return out.String()
}

// Error text below is copied from radix-runtime-contract's tensor shape,
// coordinate, and slice-bound contract; the runner uses these same trap laws.

// MatrixNew creates a zero-filled matrix with the requested dimensions.
func MatrixNew[T any](rows, cols int) MatrixMatrix[T] {
	return MatrixMatrix[T]{Data: make([]T, matrixElementCount(rows, cols)), Rows: rows, Cols: cols}
}

// MatrixFromList creates a matrix from row-major data, copying the input.
func MatrixFromList[T any](data []T, rows, cols int) MatrixMatrix[T] {
	if len(data) != matrixElementCount(rows, cols) {
		panic(TrapFailWith(ExitConversion, "list to matrix conversion failed"))
	}
	return MatrixMatrix[T]{Data: append([]T(nil), data...), Rows: rows, Cols: cols}
}

func matrixElementCount(rows, cols int) int {
	if rows < 0 || cols < 0 {
		panic(TrapFail("tensor shape dimension must be non-negative"))
	}
	const maxInt = int(^uint(0) >> 1)
	if cols != 0 && rows > maxInt/cols {
		panic(TrapFail("tensor element count overflow"))
	}
	return rows * cols
}

// Duplicata returns an independent matrix value, including its row-major data.
func (m MatrixMatrix[T]) Duplicata() MatrixMatrix[T] {
	return MatrixMatrix[T]{Data: append([]T(nil), m.Data...), Rows: m.Rows, Cols: m.Cols}
}

// Planata returns an independent flat row-major list of matrix cells.
func (m MatrixMatrix[T]) Planata() []T { return append([]T(nil), m.Data...) }

// ReadAt reads a checked matrix cell at [row, column].
func (m MatrixMatrix[T]) ReadAt(indices []int) T {
	if len(indices) != 2 || indices[0] < 0 || indices[0] >= m.Rows || indices[1] < 0 || indices[1] >= m.Cols {
		panic(TrapFail("tensor get invalid index"))
	}
	return m.Data[indices[0]*m.Cols+indices[1]]
}

// WriteAt writes a checked matrix cell at [row, column]. The receiver is a
// value, but its data backing is intentionally updated in place for cell-store
// semantics; Duplicata is used at value-copy boundaries.
func (m MatrixMatrix[T]) WriteAt(indices []int, value T) {
	if len(indices) != 2 || indices[0] < 0 || indices[0] >= m.Rows || indices[1] < 0 || indices[1] >= m.Cols {
		panic(TrapFail("tensor set invalid index"))
	}
	m.Data[indices[0]*m.Cols+indices[1]] = value
}

// MatrixIndex describes one coordinate or half-open/inclusive axis range.
type MatrixIndex struct {
	Value     int
	Start     int
	End       int
	Ranged    bool
	Inclusive bool
}

// MatrixIndexValue constructs a selector for one coordinate.
func MatrixIndexValue(value int) MatrixIndex { return MatrixIndex{Value: value} }

// MatrixIndexRange constructs a selector for a coordinate range.
func MatrixIndexRange(start, end int, inclusive bool) MatrixIndex {
	return MatrixIndex{Start: start, End: end, Ranged: true, Inclusive: inclusive}
}

// MatrixSelect applies row and column coordinate/range selectors and returns
// the selected cells as a fresh row-major matrix. With one ranged axis the
// generated caller projects Data into a vector carrier.
func MatrixSelect[T any](matrix MatrixMatrix[T], row, col MatrixIndex) MatrixMatrix[T] {
	rows := matrixAxisIndices(row, matrix.Rows)
	cols := matrixAxisIndices(col, matrix.Cols)
	data := make([]T, 0, len(rows)*len(cols))
	for _, r := range rows {
		for _, c := range cols {
			data = append(data, matrix.Data[r*matrix.Cols+c])
		}
	}
	return MatrixMatrix[T]{Data: data, Rows: len(rows), Cols: len(cols)}
}

func matrixAxisIndices(index MatrixIndex, extent int) []int {
	if !index.Ranged {
		if index.Value < 0 || index.Value >= extent {
			panic(TrapFail("tensor get invalid index"))
		}
		return []int{index.Value}
	}
	end := index.End
	if index.Inclusive {
		if end == int(^uint(0)>>1) {
			panic(TrapFail("tensor slice invalid bounds"))
		}
		end++
	}
	if index.Start < 0 || index.Start > end || end > extent {
		panic(TrapFail("tensor slice invalid bounds"))
	}
	indices := make([]int, end-index.Start)
	for i := range indices {
		indices[i] = index.Start + i
	}
	return indices
}

// MatrixElementCount is the checked cell count of a matrix shape.
func MatrixElementCount(rows, cols int) int { return matrixElementCount(rows, cols) }
