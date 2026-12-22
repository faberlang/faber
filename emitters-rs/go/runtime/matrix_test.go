package rt

import (
	"math"
	"testing"
)

func TestMatrixConstructionCopiesInputAndDuplicatesValues(t *testing.T) {
	data := []int{1, 2, 3, 4}
	matrix := MatrixFromList(data, 2, 2)
	data[0] = 9
	if got := matrix.ReadAt([]int{0, 0}); got != 1 {
		t.Fatalf("constructor retained input storage: got %d", got)
	}
	copy := matrix.Duplicata()
	copy.WriteAt([]int{0, 0}, 7)
	if got := matrix.ReadAt([]int{0, 0}); got != 1 {
		t.Fatalf("duplicate shares cell storage: got %d", got)
	}
}

func TestMatrixCheckedReadWriteAndSelection(t *testing.T) {
	matrix := MatrixFromList([]int{1, 2, 3, 4, 5, 6}, 2, 3)
	matrix.WriteAt([]int{1, 0}, 9)
	if got := matrix.ReadAt([]int{1, 0}); got != 9 {
		t.Fatalf("checked write was not visible: got %d", got)
	}
	row := MatrixSelect(matrix, MatrixIndexValue(1), MatrixIndexRange(0, 3, false))
	if row.Rows != 1 || row.Cols != 3 || row.Data[0] != 9 || row.Data[2] != 6 {
		t.Fatalf("row selection = %#v", row)
	}
	block := MatrixSelect(matrix, MatrixIndexRange(0, 1, true), MatrixIndexRange(1, 3, false))
	if block.Rows != 2 || block.Cols != 2 || block.Data[0] != 2 || block.Data[3] != 6 {
		t.Fatalf("block selection = %#v", block)
	}
}

func TestMatrixStringUsesRowFormAndFaberFloatDisplay(t *testing.T) {
	matrix := MatrixFromList([]float32{1, 2.5, -3}, 1, 3)
	if got, want := matrix.String(), "[[1.0, 2.5, -3.0]]"; got != want {
		t.Fatalf("Matrix.String() = %q, want %q", got, want)
	}
}

func TestMatrixFloorRemainderUsesDivisorSign(t *testing.T) {
	if got := FloorMod32(-5, 3); got != 1 {
		t.Fatalf("FloorMod32(-5, 3) = %v, want 1", got)
	}
	if got := FloorMod32(5, -3); got != -1 {
		t.Fatalf("FloorMod32(5, -3) = %v, want -1", got)
	}
	if got := FloorMod64(-5, 3); got != 1 {
		t.Fatalf("FloorMod64(-5, 3) = %v, want 1", got)
	}
	if got := FloorMod64(5, -3); got != -1 {
		t.Fatalf("FloorMod64(5, -3) = %v, want -1", got)
	}
	if got := FloorMod32(float32(math.Inf(1)), 3); !math.IsNaN(float64(got)) {
		t.Fatalf("FloorMod32(+Inf, 3) = %v, want NaN", got)
	}
}

func TestMatrixCheckedAccessTraps(t *testing.T) {
	matrix := MatrixFromList([]int{1, 2, 3, 4}, 2, 2)
	wantPanic(t, "tensor get invalid index", func() {
		matrix.ReadAt([]int{2, 0})
	})
	wantPanic(t, "tensor set invalid index", func() {
		matrix.WriteAt([]int{0}, 5)
	})
	wantPanic(t, "list to matrix conversion failed", func() {
		MatrixFromList([]int{1, 2}, 2, 2)
	})
}
