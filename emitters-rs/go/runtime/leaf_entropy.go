package rt

import (
	"crypto/rand"
	"encoding/binary"
	"fmt"
	"math"
	"math/bits"
	"sync"
)

// Go port of the shared entropy leaf (crates/faber-leaf/src/entropy.rs):
// `aleator:fractum`, `aleator:sortire`, `aleator:octetos`, `aleator:uuid`,
// and `aleator:semina`.
//
// The seedable draws run xoshiro256** seeded through splitmix64 — the exact
// generator the Rust leaf uses (`Rng::seed_from_u64`), so one seed gives the
// same sequence here and there. `octetos` and `uuid` read OS entropy and
// ignore `semina`; `semina` with a non-positive n returns the seedable draws
// to OS entropy.

func init() {
	registerLeaf("aleator:fractum", leafEntropyFractum)
	registerLeaf("aleator:sortire", leafEntropySortire)
	registerLeaf("aleator:octetos", leafEntropyOctetos)
	registerLeaf("aleator:uuid", leafEntropyUUID)
	registerLeaf("aleator:semina", leafEntropySemina)
}

// entropyMu guards entropyState: leaf calls arrive on their own goroutines.
var entropyMu sync.Mutex

// entropyState is the deterministic stream installed by `aleator:semina`
// while its seed is positive; nil means draws read OS entropy. The Rust leaf
// holds the same Option<Rng> under a mutex.
var entropyState *entropyRng

// entropyRng is xoshiro256**.
type entropyRng struct {
	state [4]uint64
}

// entropySeedFromU64 expands one seed into the four-word state with
// splitmix64, the Rust `Rng::seed_from_u64` path.
func entropySeedFromU64(seed uint64) *entropyRng {
	rng := &entropyRng{}
	sm := seed
	for i := range rng.state {
		rng.state[i] = entropySplitmix64(&sm)
	}
	return rng
}

// entropyFromOS seeds a generator from 32 bytes of OS entropy. Unseeded
// seedable draws use the same generator, the Rust `Rng::from_entropy` path.
func entropyFromOS() (*entropyRng, *LeafError) {
	var seed [32]byte
	if _, err := rand.Read(seed[:]); err != nil {
		return nil, leafError(LeafKindUnavailable, "")
	}
	rng := &entropyRng{}
	for i := range rng.state {
		rng.state[i] = binary.LittleEndian.Uint64(seed[i*8 : i*8+8])
	}
	return rng, nil
}

// entropyActive returns the generator to draw from. The mutex is held.
func entropyActive() (*entropyRng, *LeafError) {
	if entropyState != nil {
		return entropyState, nil
	}
	return entropyFromOS()
}

// nextU64 draws one xoshiro256** word.
func (rng *entropyRng) nextU64() uint64 {
	state := &rng.state
	result := bits.RotateLeft64(state[1]*5, 7) * 9
	t := state[1] << 17
	state[2] ^= state[0]
	state[3] ^= state[1]
	state[1] ^= state[2]
	state[0] ^= state[3]
	state[2] ^= t
	state[3] = bits.RotateLeft64(state[3], 45)
	return result
}

// genF64 draws a float in [0, 1), the Rust `gen_f64`.
func (rng *entropyRng) genF64() float64 {
	const oneHalfOpen = 0x3FF0_0000_0000_0000
	return math.Float64frombits(oneHalfOpen|(rng.nextU64()>>12)) - 1.0
}

// genI64Inclusive draws an integer in the inclusive [lo, hi] window, the
// Rust `gen_i64_inclusive`; a span over the whole i64 domain is the raw draw.
func (rng *entropyRng) genI64Inclusive(lo, hi int64) int64 {
	span := uint64(hi) - uint64(lo) + 1
	if span == 0 {
		return lo + int64(rng.nextU64())
	}
	return lo + int64(rng.nextU64Below(span))
}

// nextU64Below draws an unbiased value below span by the multiply-high
// method with rejection, the Rust `next_u64_below`.
func (rng *entropyRng) nextU64Below(span uint64) uint64 {
	x := rng.nextU64()
	high, low := bits.Mul64(x, span)
	if low < span {
		threshold := -span % span
		for low < threshold {
			x = rng.nextU64()
			high, low = bits.Mul64(x, span)
		}
	}
	return high
}

// entropySplitmix64 advances the splitmix64 state once.
func entropySplitmix64(state *uint64) uint64 {
	*state += 0x9E3779B97F4A7C15
	z := *state
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

// leafEntropyNoArgs enforces an empty argument list; any argument is
// InvalidArgument.
func leafEntropyNoArgs(args []interface{}) *LeafError {
	if len(args) != 0 {
		return leafError(LeafKindInvalidArgument, "")
	}
	return nil
}

// leafEntropyFractum answers `aleator:fractum`: a float in [0, 1).
func leafEntropyFractum(args []interface{}) (interface{}, *LeafError) {
	if fault := leafEntropyNoArgs(args); fault != nil {
		return nil, fault
	}
	entropyMu.Lock()
	defer entropyMu.Unlock()
	rng, fault := entropyActive()
	if fault != nil {
		return nil, fault
	}
	return rng.genF64(), nil
}

// leafEntropySortire answers `aleator:sortire`: an int in the inclusive
// [min, max] window; an inverted range is InvalidArgument.
func leafEntropySortire(args []interface{}) (interface{}, *LeafError) {
	min, fault := leafArgInt("aleator:sortire", args, 0)
	if fault != nil {
		return nil, fault
	}
	max, fault := leafArgInt("aleator:sortire", args, 1)
	if fault != nil {
		return nil, fault
	}
	if min > max {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	entropyMu.Lock()
	defer entropyMu.Unlock()
	rng, fault := entropyActive()
	if fault != nil {
		return nil, fault
	}
	return rng.genI64Inclusive(min, max), nil
}

// leafEntropyOctetos answers `aleator:octetos`: n bytes from OS entropy. A
// negative n is InvalidArgument.
func leafEntropyOctetos(args []interface{}) (interface{}, *LeafError) {
	n, fault := leafArgInt("aleator:octetos", args, 0)
	if fault != nil {
		return nil, fault
	}
	if n < 0 || n > int64(^uint(0)>>1) {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	bytes := make([]byte, n)
	if n == 0 {
		return bytes, nil
	}
	if _, err := rand.Read(bytes); err != nil {
		return nil, leafError(LeafKindUnavailable, "")
	}
	return bytes, nil
}

// leafEntropyUUID answers `aleator:uuid`: a version-4 UUID in the lowercase
// 8-4-4-4-12 layout.
func leafEntropyUUID(args []interface{}) (interface{}, *LeafError) {
	if fault := leafEntropyNoArgs(args); fault != nil {
		return nil, fault
	}
	var bytes [16]byte
	if _, err := rand.Read(bytes[:]); err != nil {
		return nil, leafError(LeafKindUnavailable, "")
	}
	bytes[6] = (bytes[6] & 0x0f) | 0x40
	bytes[8] = (bytes[8] & 0x3f) | 0x80
	return fmt.Sprintf("%x-%x-%x-%x-%x",
		bytes[0:4], bytes[4:6], bytes[6:8], bytes[8:10], bytes[10:16]), nil
}

// leafEntropySemina answers `aleator:semina`: a positive n installs the
// deterministic stream; zero or a negative n returns draws to OS entropy.
// The reply is unit.
func leafEntropySemina(args []interface{}) (interface{}, *LeafError) {
	n, fault := leafArgInt("aleator:semina", args, 0)
	if fault != nil {
		return nil, fault
	}
	entropyMu.Lock()
	defer entropyMu.Unlock()
	if n > 0 {
		entropyState = entropySeedFromU64(uint64(n))
	} else {
		entropyState = nil
	}
	return nil, nil
}
