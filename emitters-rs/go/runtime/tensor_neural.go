package rt

import "math"

// neuralFloat reads a floating tensor element without changing its precision.
func neuralFloat[T any](v T) float64 {
	switch x := any(v).(type) {
	case float32:
		return float64(x)
	case float64:
		return x
	default:
		panic("tensor operation requires floating-point elements")
	}
}
func neuralValue[T any](v float64) T {
	var zero T
	switch any(zero).(type) {
	case float32:
		return any(float32(v)).(T)
	case float64:
		return any(v).(T)
	default:
		panic("tensor operation requires floating-point elements")
	}
}
func neuralFinite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

func (t TensorTensor[T]) neuralMap(f func(float64) float64) TensorTensor[T] {
	in := t.liveData()
	out := make([]T, len(in))
	for i, raw := range in {
		v := neuralFloat(raw)
		if !neuralFinite(v) {
			panic("tensor activation requires finite input")
		}
		out[i] = neuralValue[T](f(v))
	}
	return TensorTensor[T]{data: out, shape: append([]int{}, t.shape...)}
}

// Relu and Gelu are elementwise activations preserving shape.
func (t TensorTensor[T]) Relu() TensorTensor[T] {
	return t.neuralMap(func(x float64) float64 { return math.Max(0, x) })
}
func (t TensorTensor[T]) Gelu() TensorTensor[T] {
	return t.neuralMap(func(x float64) float64 {
		return 0.5 * x * (1 + math.Tanh(0.7978845608028654*(x+0.044715*x*x*x)))
	})
}

func (t TensorTensor[T]) neuralNorm(axis int, epsilon T, rms bool, affine ...TensorTensor[T]) TensorTensor[T] {
	if len(t.shape) < 1 || len(t.shape) > 2 || axis != len(t.shape)-1 || TensorElementCount(t.shape) == 0 {
		panic("tensor normalization requires a non-empty rank-1 or rank-2 last axis")
	}
	eps := neuralFloat(epsilon)
	if !neuralFinite(eps) || eps <= 0 {
		panic("tensor normalization requires positive finite epsilon")
	}
	if len(affine) > 2 || (rms && len(affine) != 1) {
		panic("tensor normalization affine arguments invalid")
	}
	width := t.shape[axis]
	input := t.liveData()
	peers := make([][]T, len(affine))
	for i, a := range affine {
		if len(a.shape) != 1 || a.shape[0] != width {
			panic("tensor normalization affine shape mismatch")
		}
		peers[i] = a.liveData()
		for _, v := range peers[i] {
			if !neuralFinite(neuralFloat(v)) {
				panic("tensor normalization requires finite affine values")
			}
		}
	}
	out := make([]T, len(input))
	for base := 0; base < len(input); base += width {
		var mean, squares float64
		for _, v := range input[base : base+width] {
			x := neuralFloat(v)
			if !neuralFinite(x) {
				panic("tensor normalization requires finite input")
			}
			mean += x
		}
		if rms {
			mean = 0
		} else {
			mean /= float64(width)
		}
		for _, v := range input[base : base+width] {
			d := neuralFloat(v) - mean
			squares += d * d
		}
		variance := squares / float64(width)
		var scale float64
		if rms {
			// The host RMS path rounds the mean square and inverse root in f32.
			scale = float64(float32(1) / float32(math.Sqrt(float64(float32(variance)+float32(eps)))))
		} else {
			scale = 1 / math.Sqrt(variance+eps)
		}
		for col := 0; col < width; col++ {
			v := (neuralFloat(input[base+col]) - mean) * scale
			if len(peers) > 0 {
				v *= neuralFloat(peers[0][col])
			}
			if len(peers) > 1 {
				v += neuralFloat(peers[1][col])
			}
			out[base+col] = neuralValue[T](v)
		}
	}
	return TensorTensor[T]{data: out, shape: append([]int{}, t.shape...)}
}

func (t TensorTensor[T]) Rms_norm(axis int, epsilon T, gamma TensorTensor[T]) TensorTensor[T] {
	return t.neuralNorm(axis, epsilon, true, gamma)
}
func (t TensorTensor[T]) Layer_norm(axis int, epsilon T, affine ...TensorTensor[T]) TensorTensor[T] {
	return t.neuralNorm(axis, epsilon, false, affine...)
}

// Cross_entropy computes stable mean row-wise log-softmax loss.
func (t TensorTensor[T]) Cross_entropy(target TensorTensor[T]) T {
	if len(t.shape) < 1 || len(t.shape) > 2 || TensorElementCount(t.shape) == 0 || !tensorShapeEqual(t.shape, target.shape) {
		panic("tensor cross entropy shape mismatch")
	}
	x, y := t.liveData(), target.liveData()
	width := t.shape[len(t.shape)-1]
	var loss, unscaled float64
	batch := float64(len(x) / width)
	for base := 0; base < len(x); base += width {
		max := math.Inf(-1)
		for i := 0; i < width; i++ {
			v := neuralFloat(x[base+i])
			q := neuralFloat(y[base+i])
			if !neuralFinite(v) || !neuralFinite(q) || q < 0 || q > 1 {
				panic("tensor cross entropy requires finite logits and targets in range")
			}
			if v > max {
				max = v
			}
		}
		var tail float64
		skipped := false
		for i := 0; i < width; i++ {
			v := neuralFloat(x[base+i])
			if !skipped && v == max {
				skipped = true
			} else {
				tail += math.Exp(v - max)
			}
		}
		logsum := math.Log1p(tail)
		for i := 0; i < width; i++ {
			q := neuralFloat(y[base+i])
			if q != 0 {
				v := neuralFloat(x[base+i])
				distance := max - v
				if math.IsInf(distance, 0) {
					loss += q*(max/batch) - q*(v/batch) + q*(logsum/batch)
				} else {
					for _, term := range []float64{q * distance, q * logsum} {
						if math.IsInf(unscaled+term, 0) && neuralFinite(term) {
							loss += unscaled / batch
							unscaled = 0
						}
						unscaled += term
					}
				}
			}
		}
	}
	return neuralValue[T](loss + unscaled/batch)
}

// Rope rotates pairs according to the supplied [rows, dim/2, 3] table.
func (t TensorTensor[T]) Rope(position int, dim int, table TensorTensor[T], half bool) TensorTensor[T] {
	_ = position
	if len(t.shape) < 1 || len(t.shape) > 2 {
		panic("tensor rope requires rank 1 or 2")
	}
	width := t.shape[len(t.shape)-1]
	if dim <= 0 || dim%2 != 0 || dim > width || width == 0 {
		panic("tensor rope dimension invalid")
	}
	data := append([]T{}, t.liveData()...)
	rows := len(data) / width
	if rows == 0 || !tensorShapeEqual(table.shape, []int{rows, dim / 2, 3}) {
		panic("tensor rope table shape mismatch")
	}
	values := table.liveData()
	for row := 0; row < rows; row++ {
		for pair := 0; pair < dim/2; pair++ {
			l, r := 2*pair, 2*pair+1
			if half {
				l, r = pair, pair+dim/2
			}
			i, j := row*width+l, row*width+r
			c, s := neuralFloat(values[(row*(dim/2)+pair)*3+1]), neuralFloat(values[(row*(dim/2)+pair)*3+2])
			a, b := neuralFloat(data[i]), neuralFloat(data[j])
			// Each arithmetic operation is in the tensor element width.
			ac, bs := neuralValue[T](a*c), neuralValue[T](b*s)
			as, bc := neuralValue[T](a*s), neuralValue[T](b*c)
			data[i] = neuralValue[T](neuralFloat(ac) - neuralFloat(bs))
			data[j] = neuralValue[T](neuralFloat(as) + neuralFloat(bc))
		}
	}
	return TensorTensor[T]{data: data, shape: append([]int{}, t.shape...)}
}

// SoftmaxCausal normalizes only the visible prefix in each matrix row.
func (t TensorTensor[T]) SoftmaxCausal() TensorTensor[T] {
	rank := len(t.shape)
	if rank < 2 || rank > 4 || TensorElementCount(t.shape) == 0 {
		panic("tensor causal softmax requires non-empty rank 2 to 4")
	}
	rows, width := t.shape[rank-2], t.shape[rank-1]
	if rows <= 0 || width <= 0 {
		panic("tensor causal softmax requires positive dimensions")
	}
	input := t.liveData()
	out := make([]T, len(input))
	for base := 0; base < len(input); base += width {
		visible := ((base / width) % rows) + 1
		if visible > width {
			visible = width
		}
		max := math.Inf(-1)
		for j := 0; j < width; j++ {
			v := neuralFloat(input[base+j])
			if !neuralFinite(v) {
				panic("tensor causal softmax requires finite input")
			}
			if j < visible && v > max {
				max = v
			}
		}
		var sum float64
		for j := 0; j < visible; j++ {
			sum += math.Exp(neuralFloat(input[base+j]) - max)
		}
		for j := 0; j < visible; j++ {
			out[base+j] = neuralValue[T](math.Exp(neuralFloat(input[base+j])-max) / sum)
		}
	}
	return TensorTensor[T]{data: out, shape: append([]int{}, t.shape...)}
}
