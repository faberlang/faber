package rt

import (
	"math"
	"reflect"
	"testing"
)

func TestTensorNeuralOperations(t *testing.T) {
	x := tensorOf([]float32{-1, 0, 1, 2}, []int{2, 2})
	if got := x.Relu().Planata(); !reflect.DeepEqual(got, []float32{0, 0, 1, 2}) {
		t.Fatalf("relu: %v", got)
	}
	if got := x.Gelu().Planata(); math.Abs(float64(got[0])-(-0.15880801)) > 1e-6 {
		t.Fatalf("gelu: %v", got)
	}
	if got := x.SoftmaxCausal().Planata(); got[0] != 1 || got[1] != 0 || math.Abs(float64(got[2])-0.26894143) > 1e-6 {
		t.Fatalf("causal: %v", got)
	}
	n := tensorOf([]float32{1, 2, 3, 4}, []int{2, 2})
	w := tensorOf([]float32{2, 3}, []int{2})
	b := tensorOf([]float32{1, -1}, []int{2})
	got := n.Layer_norm(1, 0.00001, w, b).Planata()
	if math.Abs(float64(got[0])+0.99996) > 1e-5 || math.Abs(float64(got[1])-1.99994) > 1e-5 {
		t.Fatalf("layer: %v", got)
	}
	rms := n.Rms_norm(1, 0.00001, w).Planata()
	if math.Abs(float64(rms[0])-1.2649086) > 1e-6 {
		t.Fatalf("rms: %v", rms)
	}
	logits := tensorOf([]float32{1000, 999, 0, 0}, []int{2, 2})
	labels := tensorOf([]float32{1, 0, 0, 1}, []int{2, 2})
	loss := logits.Cross_entropy(labels)
	if math.Abs(float64(loss)-0.50320443) > 1e-6 {
		t.Fatalf("cross entropy: %v", loss)
	}
	extreme := tensorOf([]float64{math.MaxFloat64, -math.MaxFloat64}, []int{2})
	soft := tensorOf([]float64{0, 0.25}, []int{2})
	if got := extreme.Cross_entropy(soft); math.IsInf(got, 0) || got < 8e307 || got > 1e308 {
		t.Fatalf("weighted extreme cross entropy: %v", got)
	}
	table := tensorOf([]float32{0, 0, 1}, []int{1, 1, 3})
	v := tensorOf([]float32{1, 2, 3, 4}, []int{4})
	if got := v.Rope(0, 2, table, false).Planata(); !reflect.DeepEqual(got, []float32{-2, 1, 3, 4}) {
		t.Fatalf("rope: %v", got)
	}
	if got := v.Planata(); !reflect.DeepEqual(got, []float32{1, 2, 3, 4}) {
		t.Fatalf("input mutated: %v", got)
	}
	table2 := tensorOf([]float32{0, 0, 1, 0, 0, 1}, []int{1, 2, 3})
	if got := v.Rope(0, 4, table2, true).Planata(); !reflect.DeepEqual(got, []float32{-3, -4, 1, 2}) {
		t.Fatalf("rope half: %v", got)
	}
}

func TestTensorNeuralInvalidInputs(t *testing.T) {
	n := tensorOf([]float32{1, 2, 3, 4}, []int{2, 2})
	w := tensorOf([]float32{1, 1}, []int{2})
	wantPanic(t, "tensor normalization requires positive finite epsilon", func() { n.Rms_norm(1, 0, w) })
	wantPanic(t, "tensor normalization affine shape mismatch", func() { n.Layer_norm(1, 0.1, tensorOf([]float32{1}, []int{1})) })
	wantPanic(t, "tensor rope table shape mismatch", func() { n.Rope(0, 2, tensorOf([]float32{0, 0, 1}, []int{1, 1, 3}), false) })
	wantPanic(t, "tensor cross entropy requires finite logits and targets in range", func() { n.Cross_entropy(n) })
	wantPanic(t, "tensor activation requires finite input", func() { tensorOf([]float32{float32(math.NaN())}, []int{1}).Gelu() })
}
