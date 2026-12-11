package set3

import (
	"math"
	"math/rand/v2"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/require"
)

type nanPoint struct {
	Tag uint8 // followed by padding
	X   float64
}

type nanKeyed struct {
	Name string
	V    float32
}

// nanVariants returns n NaNs of pairwise different bit patterns, so that a
// test cannot pass because every NaN happened to be the same value.
func nanVariants(n int) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = math.Float64frombits(0x7ff8_0000_0000_0000 | uint64(i+1))
	}
	return out
}

// TestSetHoldsAtMostOneNaN verifies that a set treats every NaN as the same
// element: adding NaN again and again keeps one, the set reports that it
// contains it, and removing it removes it.
//
// This covers Set3's equality in Add, Contains and Remove for element types
// that hold floats. Go's == says NaN != NaN; relying on it alone, every Add of
// a NaN stored another copy, and since all NaNs hash alike, every copy landed
// in the same probe chain, so the set grew without bound and each insertion
// cost more than the last.
//
// It adds thousands of NaNs with distinct bit patterns to sets of float64,
// float32, complex128, a padded struct, a struct with a string and an array,
// and asserts a size of one after each fill, membership of a NaN, removal, and
// that ordinary values next to the NaN are unaffected.
func TestSetHoldsAtMostOneNaN(t *testing.T) {
	const n = 5000
	nans := nanVariants(n)

	t.Run("float64", func(t *testing.T) {
		s := Empty[float64]()
		s.Add(1.5)
		for _, v := range nans {
			s.Add(v)
		}
		require.Equal(t, uint32(2), s.Size())
		require.True(t, s.Contains(math.NaN()))
		require.True(t, s.Contains(1.5))
		require.True(t, s.Remove(nans[17]))
		require.False(t, s.Contains(math.NaN()))
		require.Equal(t, uint32(1), s.Size())
	})
	t.Run("float32", func(t *testing.T) {
		s := Empty[float32]()
		for _, v := range nans {
			s.Add(float32(v))
		}
		require.Equal(t, uint32(1), s.Size())
		require.True(t, s.Contains(float32(math.NaN())))
	})
	t.Run("complex128", func(t *testing.T) {
		s := Empty[complex128]()
		for _, v := range nans {
			s.Add(complex(v, 2))
		}
		s.Add(complex(math.NaN(), 3))
		require.Equal(t, uint32(2), s.Size(), "NaN real parts are one value, the imaginary parts still tell elements apart")
		require.True(t, s.Contains(complex(math.NaN(), 2)))
	})
	t.Run("struct with padding", func(t *testing.T) {
		s := Empty[nanPoint]()
		for _, v := range nans {
			s.Add(nanPoint{Tag: 1, X: v})
			s.Add(nanPoint{Tag: 2, X: v})
		}
		require.Equal(t, uint32(2), s.Size())
		require.True(t, s.Contains(nanPoint{Tag: 2, X: math.NaN()}))
		require.False(t, s.Contains(nanPoint{Tag: 3, X: math.NaN()}))
	})
	t.Run("struct with a string", func(t *testing.T) {
		s := Empty[nanKeyed]()
		for _, v := range nans {
			s.Add(nanKeyed{"a", float32(v)})
		}
		require.Equal(t, uint32(1), s.Size())
		require.True(t, s.Remove(nanKeyed{"a", float32(math.NaN())}))
		require.Equal(t, uint32(0), s.Size())
	})
	t.Run("array", func(t *testing.T) {
		s := Empty[[2]float64]()
		for _, v := range nans {
			s.Add([2]float64{v, 0})
		}
		require.Equal(t, uint32(1), s.Size())
	})
}

// TestNaNSurvivesCloneAndCompare verifies that a NaN stays findable in a copy
// of a set and that two sets holding a NaN compare equal.
//
// This covers the parts of Set3 that build on its equality rather than doing
// their own: Clone must carry the NaN-aware equality over, and Equals asks one
// set whether it contains the other's elements.
//
// It clones a float64 set holding a NaN, checks membership and NaN
// deduplication in the clone, and compares two independently built sets.
func TestNaNSurvivesCloneAndCompare(t *testing.T) {
	a := FromArray([]float64{1, math.NaN(), 2})
	c := a.Clone()
	require.True(t, c.Contains(math.NaN()))
	c.Add(math.Float64frombits(0xfff8_0000_0000_0042))
	require.Equal(t, uint32(3), c.Size())

	b := FromArray([]float64{math.NaN(), 2, 1})
	require.True(t, a.Equals(b))
}

// TestNaNAwareLookupDoesNotAllocate verifies that looking up float elements
// stays allocation-free now that equality can call out for NaNs.
//
// This covers the NaN path in Set3.Contains, which passes the address of the
// caller's element to an indirect call. Without hashing.Noescape that address
// would escape and every lookup of a float set would heap-allocate its key.
//
// It measures allocations of Contains on a float64 set for a NaN, a present
// number and an absent number.
func TestNaNAwareLookupDoesNotAllocate(t *testing.T) {
	s := FromArray([]float64{1, 2, math.NaN()})
	nan := math.NaN()
	allocs := testing.AllocsPerRun(1000, func() {
		_ = s.Contains(nan)
		_ = s.Contains(2)
		_ = s.Contains(3)
	})
	require.Zero(t, allocs)
}

// TestNaNIsFoundBehindAFullGroupAndAcrossTheTableEnd verifies that a set finds
// its NaN however far the NaN had to be placed from its home group, including
// when the probe sequence wraps around from the last group to the first.
//
// This covers Set3's separate probe for elements holding a NaN, which must
// walk exactly the sequence the plain probe walks: if it stopped early or did
// not wrap, a NaN stored past a full group would be added again and again.
//
// It forces every float onto the last group with one shared H2, fills that
// group with numbers so the NaN spills over the end of the table, and checks
// lookup, re-adding and removal of the NaN alongside the numbers.
func TestNaNIsFoundBehindAFullGroupAndAcrossTheTableEnd(t *testing.T) {
	set := EmptyWithCapacity[float64](64)
	groupCount := uint64(len(set.groupCtrl))
	require.GreaterOrEqual(t, groupCount, uint64(2))
	lastGroup := groupCount - 1
	h := findHashForGroupAndH2(groupCount, lastGroup, 5)
	setTestHashFunction(set, func(_ unsafe.Pointer, _ uint64) uint64 { return h })

	for i := range set3groupSize {
		set.Add(float64(i))
	}
	require.Zero(t, set3ctlrMatchEmpty(set.groupCtrl[lastGroup]), "the home group must be full for the NaN to spill over")

	set.Add(math.NaN())
	set.Add(math.Float64frombits(0x7ff8_0000_0000_0099))
	require.Equal(t, uint32(set3groupSize+1), set.Size())
	require.True(t, set.Contains(math.NaN()))
	for i := range set3groupSize {
		require.True(t, set.Contains(float64(i)))
	}

	require.True(t, set.Remove(math.NaN()))
	require.False(t, set.Contains(math.NaN()))
	require.False(t, set.Remove(math.NaN()))
	require.Equal(t, uint32(set3groupSize), set.Size())
	require.Equal(t, groupCount, uint64(len(set.groupCtrl)), "the table rehashed, so the arrangement under test was lost")
}

// slotOf returns the group and slot that hold element, scanning only occupied
// slots so that a stale value under a tombstone or an empty slot never counts.
func slotOf[T comparable](set *Set3[T], element T) (uint64, int, bool) {
	for g, ctrl := range set.groupCtrl {
		for s := range set3groupSize {
			if (ctrl>>(8*s))&0xff < 0x80 && set.groupSlot[g][s] == element {
				return uint64(g), s, true
			}
		}
	}
	return 0, 0, false
}

// TestRemoveAtMatchesTheInlineRemoval verifies that removing an element gives
// its slot back the same way whichever probe found it, so that a set behaves
// the same after removing a NaN as after removing any other element.
//
// This covers Set3.removeAt, which the NaN probe calls, against the removal
// steps Remove's plain probe carries written out for speed. The two must stay
// identical: whether a slot becomes empty or a tombstone decides where later
// probes stop, and the tombstone count decides when the table is compacted.
//
// It fills two identical sets with keys that all share one home group, so
// that full groups force tombstones, removes every element in the same random order from both,
// once through Remove and once through removeAt, and compares control words,
// slots and counters after every step, across at least one compaction.
func TestRemoveAtMatchesTheInlineRemoval(t *testing.T) {
	const n = 2000
	viaRemove := EmptyWithCapacity[uint64](n)
	// Every key homes to group 0, with H2 varying by key, so the keys form one
	// long run of full groups: removals there must leave tombstones, and enough
	// of them trigger a compaction.
	groupCount := uint64(len(viaRemove.groupCtrl))
	setTestHashFunction(viaRemove, func(p unsafe.Pointer, _ uint64) uint64 {
		return findHashForGroupAndH2(groupCount, 0, 1+*(*uint64)(p)%127)
	})
	for i := range uint64(n) {
		viaRemove.Add(i * 0x9E3779B97F4A7C15)
	}
	viaRemoveAt := viaRemove.Clone()

	order := rand.New(rand.NewPCG(7, 11)).Perm(n) //nolint:gosec // a test permutation, not security
	compactions := 0
	for _, i := range order {
		e := uint64(i) * 0x9E3779B97F4A7C15
		deadBefore := viaRemove.dead

		require.True(t, viaRemove.Remove(e))
		g, s, ok := slotOf(viaRemoveAt, e)
		require.True(t, ok)
		viaRemoveAt.removeAt(g, s)

		require.Equal(t, viaRemove.groupCtrl, viaRemoveAt.groupCtrl)
		require.Equal(t, viaRemove.groupSlot, viaRemoveAt.groupSlot)
		require.Equal(t, viaRemove.resident, viaRemoveAt.resident)
		require.Equal(t, viaRemove.dead, viaRemoveAt.dead)
		if viaRemove.dead < deadBefore {
			compactions++
		}
	}
	require.Positive(t, compactions, "the removals never compacted the table, so that path went unchecked")
	require.Zero(t, viaRemoveAt.Size())
}
