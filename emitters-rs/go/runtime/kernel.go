package rt

import (
	"errors"
	"fmt"
	"sort"
	"sync"
	"unsafe"
)

// KernelLaunch runs the lane interval as balanced, contiguous chunks on at
// most workers goroutines. Chunk indices, and therefore fault and panic
// priority, are ordered from the beginning to the end of the launch. Any panic
// raised inside a worker goroutine is captured per chunk and re-panicked on
// the launching goroutine after all workers finish so deferred handlers such
// as TrapHandle observe it cleanly.
func KernelLaunch(lanes, workers int, body func(chunk, lo, hi int) *LaneFault) error {
	if body == nil {
		return errors.New("kernel launch body is nil")
	}
	if workers < 1 {
		workers = 1
	}
	chunks := kernelChunkCount(lanes, workers)
	total := lanes
	if total < 0 {
		total = 0
	}
	workerCount := min(workers, chunks)
	indices := make(chan int, chunks)
	faults := make([]*LaunchFault, chunks)
	panics := make([]any, chunks)
	hasPanic := make([]bool, chunks)
	var wg sync.WaitGroup
	wg.Add(workerCount)
	for range workerCount {
		go func() {
			defer wg.Done()
			for chunk := range indices {
				lo, hi := kernelChunkRange(total, chunk, chunks)
				func() {
					defer func() {
						if r := recover(); r != nil {
							panics[chunk] = r
							hasPanic[chunk] = true
						}
					}()
					if fault := body(chunk, lo, hi); fault != nil {
						faults[chunk] = &LaunchFault{Chunk: chunk, Lane: fault.Lane, Cause: fault.Err}
					}
				}()
			}
		}()
	}
	for chunk := range chunks {
		indices <- chunk
	}
	close(indices)
	wg.Wait()
	for chunk := range chunks {
		if hasPanic[chunk] {
			panic(panics[chunk])
		}
		if faults[chunk] != nil {
			return faults[chunk]
		}
	}
	return nil
}

func kernelChunkCount(lanes, workers int) int {
	if workers < 1 {
		workers = 1
	}
	budget := int(^uint(0) >> 1)
	if workers <= budget/4 {
		budget = 4 * workers
	}
	count := min(lanes, budget)
	return max(1, count)
}

// kernelChunkRange ports radix-device-cpu's chunk_workgroups partition: the
// first total%count chunks receive one extra lane.
func kernelChunkRange(total, chunk, count int) (int, int) {
	if total < 0 {
		total = 0
	}
	count = max(1, count)
	base, extra := total/count, total%count
	lo := chunk*base + min(chunk, extra)
	hi := lo + base
	if chunk < extra {
		hi++
	}
	return lo, hi
}

// LaneFault reports a recoverable fault at Lane. Err is optional; a nil Err
// still records the lane as the chunk's stopping point.
type LaneFault struct {
	Lane int
	Err  error
}

// LaunchFault is the earliest chunk fault selected after all chunks finish.
// KernelOut.Publish uses its chunk and lane to retain only the committed prefix.
type LaunchFault struct {
	Chunk int
	Lane  int
	Cause error
}

func (f *LaunchFault) Error() string {
	if f.Cause == nil {
		return fmt.Sprintf("kernel fault in chunk %d at lane %d", f.Chunk, f.Lane)
	}
	return fmt.Sprintf("kernel fault in chunk %d at lane %d: %v", f.Chunk, f.Lane, f.Cause)
}

func (f *LaunchFault) Unwrap() error { return f.Cause }

type kernelWrite[T comparable] struct {
	lane  int
	index int
	value T
	order uint64
}

// KernelOut is a typed per-chunk sparse overlay over the immutable snapshot
// captured at launch start. radix-device-cpu's workspace forks each writable
// tensor from that launch snapshot for a chunk, then reuses the chunk-local
// mutable tensor across its lanes: a later lane in one chunk sees earlier
// lanes' writes, but other chunks never do. Read and Write preserve that
// behavior here.
type KernelOut[T comparable] struct {
	buffer   int
	snapshot []T
	mu       sync.RWMutex
	writes   map[int][]kernelWrite[T]
	next     uint64
}

// NewKernelOut creates a write log for buffer over a copy of snapshot.
func NewKernelOut[T comparable](buffer int, snapshot []T) *KernelOut[T] {
	return &KernelOut[T]{
		buffer:   buffer,
		snapshot: append([]T(nil), snapshot...),
		writes:   make(map[int][]kernelWrite[T]),
	}
}

// Read returns the latest value written to index by this chunk, or the
// launch-start snapshot value when this chunk has not written the element.
func (out *KernelOut[T]) Read(chunk, index int) (T, error) {
	var zero T
	if index < 0 || index >= len(out.snapshot) {
		return zero, fmt.Errorf("kernel output index %d out of range", index)
	}
	out.mu.RLock()
	defer out.mu.RUnlock()
	writes := out.writes[chunk]
	for i := len(writes) - 1; i >= 0; i-- {
		if writes[i].index == index {
			return writes[i].value, nil
		}
	}
	return out.snapshot[index], nil
}

// Write records a chunk-local value at lane and index. The first argument is
// the chunk index supplied to KernelLaunch; lane identifies the writer for
// fault-prefix publication.
func (out *KernelOut[T]) Write(chunk, lane, index int, value T) error {
	if chunk < 0 || lane < 0 {
		return errors.New("kernel output chunk and lane must be non-negative")
	}
	if index < 0 || index >= len(out.snapshot) {
		return fmt.Errorf("kernel output index %d out of range", index)
	}
	out.mu.Lock()
	out.next++
	out.writes[chunk] = append(out.writes[chunk], kernelWrite[T]{
		lane: lane, index: index, value: value, order: out.next,
	})
	out.mu.Unlock()
	return nil
}

type publishedWrite[T comparable] struct {
	chunk int
	index int
	value T
}

// Publish validates cross-chunk byte overlap and applies writes in chunk
// order. When launchErr is the LaunchFault returned by KernelLaunch, chunks
// after its chunk are suppressed and that chunk retains writes through the
// faulting lane (writes made before the fault was raised there).
func (out *KernelOut[T]) Publish(launchErr error) ([]T, error) {
	fault := (*LaunchFault)(nil)
	if launchErr != nil {
		_ = errors.As(launchErr, &fault)
	}

	out.mu.RLock()
	defer out.mu.RUnlock()
	byChunk := make(map[int]map[int]kernelWrite[T])
	for chunk, writes := range out.writes {
		if fault != nil && chunk > fault.Chunk {
			continue
		}
		for _, write := range writes {
			if fault != nil && chunk == fault.Chunk && write.lane > fault.Lane {
				continue
			}
			own := byChunk[chunk]
			if own == nil {
				own = make(map[int]kernelWrite[T])
				byChunk[chunk] = own
			}
			previous, exists := own[write.index]
			if !exists || write.order > previous.order {
				own[write.index] = write
			}
		}
	}

	// Equal-to-snapshot final values are not writes: they cannot cause a
	// cross-chunk overlap and need no publication.
	writes := make([]publishedWrite[T], 0)
	for chunk, own := range byChunk {
		for index, write := range own {
			if write.value != out.snapshot[index] {
				writes = append(writes, publishedWrite[T]{chunk: chunk, index: index, value: write.value})
			}
		}
	}
	sort.Slice(writes, func(i, j int) bool {
		if writes[i].index != writes[j].index {
			return writes[i].index < writes[j].index
		}
		return writes[i].chunk < writes[j].chunk
	})
	if elementBytes := int(unsafe.Sizeof(*new(T))); elementBytes > 0 {
		for i := 0; i < len(writes); {
			j := i + 1
			for j < len(writes) && writes[j].index == writes[i].index {
				j++
			}
			if j-i > 1 {
				start := writes[i].index * elementBytes
				end := start + elementBytes
				return append([]T(nil), out.snapshot...), fmt.Errorf(
					"buffer %d: chunks %d and %d both write bytes %d..%d (lanes must write disjoint ranges)",
					out.buffer, writes[i].chunk, writes[i+1].chunk, start, end,
				)
			}
			i = j
		}
	}

	sort.Slice(writes, func(i, j int) bool {
		if writes[i].chunk != writes[j].chunk {
			return writes[i].chunk < writes[j].chunk
		}
		return writes[i].index < writes[j].index
	})
	result := append([]T(nil), out.snapshot...)
	for _, write := range writes {
		result[write.index] = write.value
	}
	return result, nil
}
