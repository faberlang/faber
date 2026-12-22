package rt

import (
	"fmt"
	"math"
)

// The Faber numeric `intervallum` carrier for generated Go programs
// (codegen-readability T1-G8): two numeric bounds plus an inclusivity tag.
//
// Generic methods rely on Go's type-set arithmetic, which is valid for the
// closed union of Faber's numeric bound types. The carrier type and the
// constructor are spelled by the compiler's canonical helper table
// (`rt.IntervallumIntervallum`, `rt.IntervallumValue`); the operations are
// methods carrying the Latin names the call sites use.
//
// No operation here is a store: arithmetic computes in the bound type, and a
// width limit applies only where a result leaves into a bounded cell.

type intervallumNum interface {
	~int | ~int32 | ~int64 | ~uint | ~uint32 | ~uint64 | ~float32 | ~float64
}

// IntervallumIntervallum is the numeric interval carrier.
type IntervallumIntervallum[T intervallumNum] struct {
	initium T
	finis   T
	kind    int
	// gradus is the stored stride between successive members (zero = unset,
	// i.e. the step-1 interval).
	gradus T
}

// IntervallumValue builds an interval from its bounds and inclusivity tag
// (0 exclusive, 1 inclusive; 2 and 3 are their ascending-only forms). An optional trailing stride
// carries a stepped range (`0‥10 step 2`); a missing or non-positive stride
// keeps the step-1 interval.
func IntervallumValue[T intervallumNum](initium T, finis T, kind int, gradus ...T) IntervallumIntervallum[T] {
	var stride T
	if len(gradus) > 0 {
		stride = gradus[0]
	}
	return IntervallumIntervallum[T]{initium: initium, finis: finis, kind: kind, gradus: stride}
}

// gressus is the effective stride: the stored gradus when set, else 1.
func (i IntervallumIntervallum[T]) gressus() T {
	if i.gradus > 0 {
		return i.gradus
	}
	return T(1)
}

func intervallumMin[T intervallumNum](a T, b T) T {
	if a <= b {
		return a
	}
	return b
}

func intervallumMax[T intervallumNum](a T, b T) T {
	if a >= b {
		return a
	}
	return b
}

// Forma renders the interval as its construction literal: `2‥5` for an
// exclusive end, `2…9` for an inclusive one, and a written stride after
// ` per ` so `0…9 step 3` prints `0…9 per 3`. The ascending-only kinds (2 and
// 3) keep the inclusivity of the kind they extend. An optional formatter
// renders each bound and the stride in the bound type's display form.
func (i IntervallumIntervallum[T]) Forma(formatters ...func(T) string) string {
	format := func(value T) string { return fmt.Sprint(value) }
	if len(formatters) > 0 {
		format = formatters[0]
	}
	glyph := "‥"
	if i.kind%2 == 1 {
		glyph = "…"
	}
	text := format(i.initium) + glyph + format(i.finis)
	if i.gradus > 0 {
		text += " per " + format(i.gradus)
	}
	return text
}

// Continet reports membership, honoring both the bounds and the stride: a value
// of a stepped interval is a member only when it is congruent to initium modulo
// the stride.
func (i IntervallumIntervallum[T]) Continet(value T) bool {
	ascending := i.initium <= i.finis
	if i.kind >= 2 && !ascending {
		return false
	}
	within := false
	if i.kind%2 == 1 {
		if ascending {
			within = value >= i.initium && value <= i.finis
		} else {
			within = value <= i.initium && value >= i.finis
		}
	} else {
		if ascending {
			within = value >= i.initium && value < i.finis
		} else {
			within = value <= i.initium && value > i.finis
		}
	}
	if !within {
		return false
	}
	gradus := float64(i.gressus())
	if gradus <= 1 {
		return true
	}
	return math.Mod(float64(value)-float64(i.initium), gradus) == 0
}

func (i IntervallumIntervallum[T]) Longitudo() int {
	if i.kind >= 2 && i.initium > i.finis {
		return 0
	}
	var span T
	if i.initium <= i.finis {
		span = i.finis - i.initium
	} else {
		span = i.initium - i.finis
	}
	gradus := int(i.gressus())
	if gradus < 1 {
		gradus = 1
	}
	steps := int(span) / gradus
	if i.kind%2 == 1 {
		return steps + 1
	}
	if int(span)%gradus != 0 {
		return steps + 1
	}
	return steps
}

func (i IntervallumIntervallum[T]) Coercere(value T) T {
	if i.vacua() {
		return value
	}
	if i.Continet(value) {
		return value
	}
	lo := intervallumMin(i.initium, i.finis)
	hi := intervallumMax(i.initium, i.finis)
	loValid := lo
	hiValid := hi
	if i.kind%2 == 0 && i.initium > i.finis {
		loValid = lo + 1
	}
	if i.kind%2 == 0 && i.initium <= i.finis {
		hiValid = hi - 1
	}
	if value < loValid {
		return loValid
	}
	if value > hiValid {
		return hiValid
	}
	return value
}

func (i IntervallumIntervallum[T]) CoercereIntervallum(target IntervallumIntervallum[T]) IntervallumIntervallum[T] {
	if i.vacua() || target.vacua() {
		panic(TrapFail("interval clamp produced an empty interval"))
	}
	aAsc := i.initium <= i.finis
	aRawLo := intervallumMin(i.initium, i.finis)
	aRawHi := intervallumMax(i.initium, i.finis)
	aLo := aRawLo
	aHi := aRawHi
	if i.kind%2 == 0 && !aAsc {
		aLo = aRawLo + 1
	}
	if i.kind%2 == 0 && aAsc {
		aHi = aRawHi - 1
	}

	bAsc := target.initium <= target.finis
	bRawLo := intervallumMin(target.initium, target.finis)
	bRawHi := intervallumMax(target.initium, target.finis)
	bLo := bRawLo
	bHi := bRawHi
	if target.kind%2 == 0 && !bAsc {
		bLo = bRawLo + 1
	}
	if target.kind%2 == 0 && bAsc {
		bHi = bRawHi - 1
	}

	lo := intervallumMax(aLo, bLo)
	hi := intervallumMin(aHi, bHi)
	if lo > hi {
		panic(TrapFail("interval clamp produced an empty interval"))
	}

	bInc := target.kind%2 == 1
	if aAsc {
		if !bInc && hi+1 > hi {
			return IntervallumIntervallum[T]{initium: lo, finis: hi + 1, kind: 0, gradus: target.gressus()}
		}
		return IntervallumIntervallum[T]{initium: lo, finis: hi, kind: 1, gradus: target.gressus()}
	}
	if !bInc && lo-1 < lo {
		return IntervallumIntervallum[T]{initium: hi, finis: lo - 1, kind: 0, gradus: target.gressus()}
	}
	return IntervallumIntervallum[T]{initium: hi, finis: lo, kind: 1, gradus: target.gressus()}
}

func (i IntervallumIntervallum[T]) AdLista() []T {
	count := i.Longitudo()
	if count <= 0 {
		return []T{}
	}
	out := make([]T, 0, count)
	cursor := i.initium
	gradus := i.gressus()
	for n := 0; n < count; n++ {
		out = append(out, cursor)
		if i.initium <= i.finis {
			cursor = cursor + gradus
		} else {
			cursor = cursor - gradus
		}
	}
	return out
}

// IntervallumCursor walks an IntervallumIntervallum[T] one member at a time
// without computing Longitudo or allocating a slice.
type IntervallumCursor[T intervallumNum] struct {
	cursor    T
	finis     T
	gradus    T
	asc       bool
	inclusive bool
	done      bool
}

// Itera returns a cursor over the members of the interval.
func (i IntervallumIntervallum[T]) Itera() IntervallumCursor[T] {
	asc := i.initium <= i.finis
	inclusive := i.kind%2 == 1
	done := (i.kind >= 2 && !asc) || (!inclusive && i.initium == i.finis)
	return IntervallumCursor[T]{
		cursor:    i.initium,
		finis:     i.finis,
		gradus:    i.gressus(),
		asc:       asc,
		inclusive: inclusive,
		done:      done,
	}
}

// Habet reports whether the cursor holds a current member.
func (c *IntervallumCursor[T]) Habet() bool {
	return !c.done
}

// Valor returns the current member.
func (c *IntervallumCursor[T]) Valor() T {
	return c.cursor
}

// Perge advances the cursor by one stride without overflowing T.
func (c *IntervallumCursor[T]) Perge() {
	if c.done {
		return
	}
	if c.asc {
		if c.cursor < 0 && c.finis >= 0 {
			next := c.cursor + c.gradus
			if next <= c.cursor {
				c.done = true
				return
			}
			if (c.inclusive && next <= c.finis) || (!c.inclusive && next < c.finis) {
				c.cursor = next
				return
			}
			c.done = true
			return
		}
		rem := c.finis - c.cursor
		if (c.inclusive && rem >= c.gradus) || (!c.inclusive && rem > c.gradus) {
			next := c.cursor + c.gradus
			if next <= c.cursor {
				c.done = true
				return
			}
			c.cursor = next
			return
		}
		c.done = true
		return
	}
	if c.cursor >= 0 && c.finis < 0 {
		next := c.cursor - c.gradus
		if next >= c.cursor {
			c.done = true
			return
		}
		if (c.inclusive && next >= c.finis) || (!c.inclusive && next > c.finis) {
			c.cursor = next
			return
		}
		c.done = true
		return
	}
	rem := c.cursor - c.finis
	if (c.inclusive && rem >= c.gradus) || (!c.inclusive && rem > c.gradus) {
		next := c.cursor - c.gradus
		if next >= c.cursor {
			c.done = true
			return
		}
		c.cursor = next
		return
	}
	c.done = true
}

// vacua only inspects bounds: Longitudo narrows to int and is not a safe
// emptiness test for fractional or very large intervals.
func (i IntervallumIntervallum[T]) vacua() bool {
	return (i.kind >= 2 && i.initium > i.finis) || (i.kind%2 == 0 && i.initium == i.finis)
}

func (i IntervallumIntervallum[T]) closedBounds() (T, T, bool) {
	if i.vacua() {
		var zero T
		return zero, zero, false
	}
	inclusive := i.kind%2 == 1
	if i.kind >= 2 || i.initium <= i.finis {
		hi := i.finis
		if !inclusive {
			hi = hi - 1
		}
		return i.initium, hi, true
	}
	lo := i.finis
	if !inclusive {
		lo = lo + 1
	}
	return lo, i.initium, true
}

func intervalClosedIncluded[T intervallumNum](inner IntervallumIntervallum[T], outer IntervallumIntervallum[T], strict bool) bool {
	iLo, iHi, iOk := inner.closedBounds()
	oLo, oHi, oOk := outer.closedBounds()
	if !iOk && !oOk {
		return !strict
	}
	if !iOk {
		return true
	}
	if !oOk {
		return false
	}
	return oLo <= iLo && iHi <= oHi && (!strict || oLo < iLo || iHi < oHi)
}

func (a IntervallumIntervallum[T]) Subseteq(b IntervallumIntervallum[T]) bool {
	return intervalClosedIncluded(a, b, false)
}

func (a IntervallumIntervallum[T]) Subset(b IntervallumIntervallum[T]) bool {
	return intervalClosedIncluded(a, b, true)
}

func (a IntervallumIntervallum[T]) Supseteq(b IntervallumIntervallum[T]) bool {
	return intervalClosedIncluded(b, a, false)
}

func (a IntervallumIntervallum[T]) Supset(b IntervallumIntervallum[T]) bool {
	return intervalClosedIncluded(b, a, true)
}

func (a IntervallumIntervallum[T]) Inter(b IntervallumIntervallum[T]) *IntervallumIntervallum[T] {
	if a.vacua() || b.vacua() {
		return nil
	}
	lo := intervallumMax(intervallumMin(a.initium, a.finis), intervallumMin(b.initium, b.finis))
	hi := intervallumMin(intervallumMax(a.initium, a.finis), intervallumMax(b.initium, b.finis))
	if lo > hi {
		return nil
	}
	newLo := lo
	for {
		if a.Continet(newLo) && b.Continet(newLo) {
			break
		}
		if newLo >= hi {
			return nil
		}
		newLo = newLo + 1
	}
	newHi := hi
	for {
		if a.Continet(newHi) && b.Continet(newHi) {
			break
		}
		if newHi <= newLo {
			return nil
		}
		newHi = newHi - 1
	}
	if a.initium > a.finis {
		return &IntervallumIntervallum[T]{initium: newHi, finis: newLo, kind: 1}
	}
	return &IntervallumIntervallum[T]{initium: newLo, finis: newHi, kind: 1}
}

func (a IntervallumIntervallum[T]) Union(b IntervallumIntervallum[T]) *IntervallumIntervallum[T] {
	if a.vacua() {
		return &b
	}
	if b.vacua() {
		return &a
	}
	if a.Inter(b) == nil && !a.touches(b) {
		return nil
	}
	lo := intervallumMin(intervallumMin(a.initium, a.finis), intervallumMin(b.initium, b.finis))
	hi := intervallumMax(intervallumMax(a.initium, a.finis), intervallumMax(b.initium, b.finis))
	newLo := lo
	for {
		if a.Continet(newLo) || b.Continet(newLo) {
			break
		}
		newLo = newLo + 1
	}
	newHi := hi
	for {
		if a.Continet(newHi) || b.Continet(newHi) {
			break
		}
		newHi = newHi - 1
	}
	if a.initium > a.finis {
		return &IntervallumIntervallum[T]{initium: newHi, finis: newLo, kind: 1}
	}
	return &IntervallumIntervallum[T]{initium: newLo, finis: newHi, kind: 1}
}

func (a IntervallumIntervallum[T]) touches(b IntervallumIntervallum[T]) bool {
	if a.finis == b.initium && (a.Continet(b.initium) || b.Continet(a.finis)) {
		return true
	}
	if b.finis == a.initium && (b.Continet(a.initium) || a.Continet(b.finis)) {
		return true
	}
	loA := intervallumMin(a.initium, a.finis)
	hiA := intervallumMax(a.initium, a.finis)
	loB := intervallumMin(b.initium, b.finis)
	hiB := intervallumMax(b.initium, b.finis)
	actualHiA := hiA
	if !a.Continet(hiA) {
		actualHiA = hiA - 1
	}
	actualLoB := loB
	if !b.Continet(loB) {
		actualLoB = loB + 1
	}
	if actualHiA+1 == actualLoB {
		return true
	}
	actualHiB := hiB
	if !b.Continet(hiB) {
		actualHiB = hiB - 1
	}
	actualLoA := loA
	if !a.Continet(loA) {
		actualLoA = loA + 1
	}
	if actualHiB+1 == actualLoA {
		return true
	}
	return false
}
