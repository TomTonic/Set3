package set3

import (
	"math/rand/v2"
	"testing"

	"github.com/TomTonic/Set3/hashing"
	"github.com/stretchr/testify/require"
)

// TestHashWordIsTheLibraryHash makes sure sets of integers spread their
// elements with the hash this library has tested for quality, not with a copy
// that has drifted away from it.
//
// Set3 repeats hashing.WH64Det as hashWord so that the compiler can inline it
// into programs that do not import package hashing.
//
// It compares the two over the extremes and random pairs of value and seed and
// requires identical results.
func TestHashWordIsTheLibraryHash(t *testing.T) {
	edges := []uint64{0, 1, 1 << 31, 1 << 32, 1 << 63, ^uint64(0), hashing.P1}
	for _, v := range edges {
		for _, seed := range edges {
			require.Equal(t, hashing.WH64Det(v, seed), hashWord(v, seed), "value %#x, seed %#x", v, seed)
		}
	}
	rng := rand.New(rand.NewPCG(1, 2)) //nolint:gosec // reproducible test data
	for range 10_000 {
		v, seed := rng.Uint64(), rng.Uint64()
		require.Equal(t, hashing.WH64Det(v, seed), hashWord(v, seed), "value %#x, seed %#x", v, seed)
	}
}

// TestHashHalfWordIsTheLibraryHash is TestHashWordIsTheLibraryHash for sets of
// 32-bit integers: they, too, must spread their elements with the hash this
// library has tested for quality.
//
// Set3 repeats hashing.WH32DetGR as hashHalfWord for the same reason.
//
// It compares the two over the extremes and random pairs of value and seed and
// requires identical results.
func TestHashHalfWordIsTheLibraryHash(t *testing.T) {
	seeds := []uint64{0, 1, 1 << 63, ^uint64(0), hashing.P1}
	for _, v := range []uint32{0, 1, 1 << 16, 1 << 31, ^uint32(0)} {
		for _, seed := range seeds {
			require.Equal(t, hashing.WH32DetGR(v, seed), hashHalfWord(v, seed), "value %#x, seed %#x", v, seed)
		}
	}
	rng := rand.New(rand.NewPCG(3, 4)) //nolint:gosec // reproducible test data
	for range 10_000 {
		v, seed := rng.Uint32(), rng.Uint64()
		require.Equal(t, hashing.WH32DetGR(v, seed), hashHalfWord(v, seed), "value %#x, seed %#x", v, seed)
	}
}

type hashTestID uint64

type hashTestID32 int32

// TestHashesAsWordOnlyForIntegers makes sure the shortcut for integers is
// never taken for an element type whose equal values can differ in their bits,
// which would make a set lose elements such as -0.0.
//
// Set3 hashes 64-bit and 32-bit integers without a function call; hashesAsWord decides at
// construction which element types qualify.
//
// It asserts the decision for the integer types, a type defined on one, and
// types of the same width that must not qualify.
func TestHashesAsWordOnlyForIntegers(t *testing.T) {
	type wrapped struct{ F float64 }
	for _, tc := range []struct {
		name      string
		got, want bool
	}{
		{"uint64 qualifies", hashesAsWord[uint64](), true},
		{"int64 qualifies", hashesAsWord[int64](), true},
		{"int qualifies", hashesAsWord[int](), true},
		{"uint qualifies", hashesAsWord[uint](), true},
		{"a type defined on uint64 qualifies", hashesAsWord[hashTestID](), true},
		{"float64 does not", hashesAsWord[float64](), false},
		{"a struct around a float64 does not", hashesAsWord[wrapped](), false},
		{"complex64 does not", hashesAsWord[complex64](), false},
		{"uint32 qualifies", hashesAsWord[uint32](), true},
		{"int32 qualifies", hashesAsWord[int32](), true},
		{"a type defined on int32 qualifies", hashesAsWord[hashTestID32](), true},
		{"float32 does not", hashesAsWord[float32](), false},
		{"a four-byte array does not", hashesAsWord[[4]byte](), false},
		{"uint16 does not", hashesAsWord[uint16](), false},
		{"a pointer does not", hashesAsWord[*int](), false},
		{"an interface does not", hashesAsWord[any](), false},
		{"string does not", hashesAsWord[string](), false},
	} {
		t.Run(tc.name, func(t *testing.T) { require.Equal(t, tc.want, tc.got) })
	}
}

// checkHashPath fills a set with key(0..n), removes every third element, adds
// enough new ones to make it compact or rehash, and checks membership.
func checkHashPath[T comparable](t *testing.T, key func(int) T) {
	t.Helper()
	const n = 2000
	s := Empty[T]()
	for i := range n {
		s.Add(key(i))
	}
	for i := 0; i < n; i += 3 {
		require.True(t, s.Remove(key(i)), "element %d was added", i)
	}
	for i := n; i < 2*n; i++ {
		s.Add(key(i))
	}
	c := s.Clone()
	s.Rehash()
	for i := range 3 * n {
		want := (i < n && i%3 != 0) || (i >= n && i < 2*n)
		require.Equal(t, want, s.Contains(key(i)), "element %d", i)
		require.Equal(t, want, c.Contains(key(i)), "element %d in the clone", i)
	}
}

// TestElementsAreFoundOnEveryHashPath makes sure a set finds exactly what it
// holds whatever its element type, after growing, removing, cloning and
// rehashing.
//
// Set3 hashes 64-bit and 32-bit integers inline and every other type through a function
// value, and both choices are written out in Contains, Add, Remove, the rehash
// and the compaction. A place that chose differently would lose elements.
//
// It runs one scenario through all of these for integers, for other types of
// the same width, and for types of other widths.
func TestElementsAreFoundOnEveryHashPath(t *testing.T) {
	type pair struct{ a, b uint32 }
	t.Run("uint64", func(t *testing.T) { checkHashPath(t, func(i int) uint64 { return uint64(i) << 40 }) }) //nolint:gosec
	t.Run("int64", func(t *testing.T) { checkHashPath(t, func(i int) int64 { return -int64(i) }) })
	t.Run("int", func(t *testing.T) { checkHashPath(t, func(i int) int { return i }) })
	t.Run("type defined on uint64", func(t *testing.T) { checkHashPath(t, func(i int) hashTestID { return hashTestID(i) }) }) //nolint:gosec
	t.Run("float64", func(t *testing.T) { checkHashPath(t, func(i int) float64 { return float64(i) / 7 }) })
	t.Run("eight-byte struct", func(t *testing.T) {
		checkHashPath(t, func(i int) pair { return pair{uint32(i), 7} }) //nolint:gosec
	})
	t.Run("uint32", func(t *testing.T) { checkHashPath(t, func(i int) uint32 { return uint32(i) }) }) //nolint:gosec
	t.Run("type defined on int32", func(t *testing.T) {
		checkHashPath(t, func(i int) hashTestID32 { return -hashTestID32(i) }) //nolint:gosec
	})
	t.Run("float32", func(t *testing.T) { checkHashPath(t, func(i int) float32 { return float32(i) / 7 }) })
	t.Run("four-byte array", func(t *testing.T) {
		checkHashPath(t, func(i int) [4]byte { return [4]byte{byte(i), byte(i >> 8), 7, 9} }) //nolint:gosec
	})
	t.Run("any", func(t *testing.T) { checkHashPath(t, func(i int) any { return i }) })
}

// checkNoAllocs requires lookups, adds of a present element and removals of an
// absent one to leave the heap alone.
func checkNoAllocs[T comparable](t *testing.T, present, absent T) {
	t.Helper()
	s := From(present)
	require.Zero(t, testing.AllocsPerRun(100, func() {
		if !s.Contains(present) || s.Contains(absent) || s.Remove(absent) {
			panic("wrong membership")
		}
		s.Add(present)
	}))
}

// TestOperationsDoNotAllocateForTheHash makes sure looking something up never
// costs the caller a heap allocation, whatever the element type.
//
// Set3 hands the hash function a pointer to the element; only noescape keeps
// the compiler from moving the element to the heap for that.
//
// It asserts zero allocations for integers, which are hashed without a
// pointer, and for a string, a float and structs, which are not.
func TestOperationsDoNotAllocateForTheHash(t *testing.T) {
	type small struct{ a, b uint32 }
	type large struct {
		A [8]uint64
		F float64
	}
	t.Run("uint64", func(t *testing.T) { checkNoAllocs[uint64](t, 1, 2) })
	t.Run("uint32", func(t *testing.T) { checkNoAllocs[uint32](t, 1, 2) })
	t.Run("string", func(t *testing.T) { checkNoAllocs(t, "present", "absent") })
	t.Run("float64", func(t *testing.T) { checkNoAllocs(t, 1.5, 2.5) })
	t.Run("eight-byte struct", func(t *testing.T) { checkNoAllocs(t, small{a: 1}, small{b: 1}) })
	t.Run("large struct", func(t *testing.T) { checkNoAllocs(t, large{F: 1}, large{F: 2}) })
}
