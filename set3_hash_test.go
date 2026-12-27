package set3

import (
	"math"
	"math/rand/v2"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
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

// TestFloatHashesAreTheLibraryHashes makes sure a set of floats finds -0.0 when
// it holds +0.0 and any NaN when it holds one, and otherwise spreads its
// elements with the hash this library has tested for quality.
//
// Set3 repeats hashing.HashF64WHdet and hashing.HashF32SM in a form that works
// on the bits of the float, so that the compiler can inline them.
//
// It compares both with the originals over zeros, infinities, the values next
// to the infinities, NaNs of either sign and random bit patterns, and requires
// identical results. The special patterns are also compared with each other.
func TestFloatHashesAreTheLibraryHashes(t *testing.T) {
	bits64 := []uint64{0, 1 << 63, 1, 1<<63 | 1, 0x7fefffffffffffff, 0x7ff0000000000000, 0xfff0000000000000,
		0x7ff0000000000001, 0xfff0000000000001, 0x7ff8000000000000, 0x7ff8000000000001, 0xffffffffffffffff}
	bits32 := []uint32{0, 1 << 31, 1, 1<<31 | 1, 0x7f7fffff, 0x7f800000, 0xff800000,
		0x7f800001, 0xff800001, 0x7fc00000, 0x7fc00001, 0xffffffff}
	rng := rand.New(rand.NewPCG(5, 6)) //nolint:gosec // reproducible test data
	for range 10_000 {
		bits64, bits32 = append(bits64, rng.Uint64()), append(bits32, rng.Uint32())
	}
	for _, seed := range []uint64{0, 1, ^uint64(0), rng.Uint64()} {
		for i := range bits64 {
			b64, b32 := bits64[i], bits32[i]
			require.Equal(t, hashing.HashF64WHdet(unsafe.Pointer(&b64), seed), hashWord(foldFloat64(b64), seed), "bits %#x", b64) //nolint:gosec
			require.Equal(t, hashing.HashF32SM(unsafe.Pointer(&b32), seed), hashFloat32(b32, seed), "bits %#x", b32)              //nolint:gosec
		}
		require.Equal(t, hashFloat32(0, seed), hashFloat32(1<<31, seed), "both zeros")
		require.Equal(t, hashFloat32(0x7fc00000, seed), hashFloat32(0xff800001, seed), "two NaNs")
		require.NotEqual(t, hashFloat32(0x7f800000, seed), hashFloat32(0xff800000, seed), "both infinities")
	}
	require.Equal(t, foldFloat64(0), foldFloat64(1<<63), "both zeros")
	require.Equal(t, foldFloat64(0x7ff8000000000000), foldFloat64(0xfff0000000000001), "two NaNs")
	require.NotEqual(t, foldFloat64(0x7ff0000000000000), foldFloat64(0xfff0000000000000), "both infinities")
}

type hashTestID uint64

type hashTestFloat float64

type hashTestString string

type hashTestID32 int32

// TestHashesAsWordOnlyForPlainBits makes sure the shortcut for plain words is
// never taken for an element type whose equal values can differ in their bits,
// which would make a set lose elements such as -0.0.
//
// Set3 hashes integers of 64 and 32 bits and pointers without a function call; hashesAsWord decides at
// construction which element types qualify.
//
// It asserts the decision for the integer and pointer types, types defined on them, and
// types of the same width that must not qualify.
func TestHashesAsWordOnlyForPlainBits(t *testing.T) {
	type wrapped struct{ F float64 }
	for _, tc := range []struct {
		name      string
		got, want bool
	}{
		{"uint64 qualifies", hashesAsWord(kindOf[uint64]()), true},
		{"int64 qualifies", hashesAsWord(kindOf[int64]()), true},
		{"int qualifies", hashesAsWord(kindOf[int]()), true},
		{"uint qualifies", hashesAsWord(kindOf[uint]()), true},
		{"a type defined on uint64 qualifies", hashesAsWord(kindOf[hashTestID]()), true},
		{"float64 does not", hashesAsWord(kindOf[float64]()), false},
		{"a struct around a float64 does not", hashesAsWord(kindOf[wrapped]()), false},
		{"complex64 does not", hashesAsWord(kindOf[complex64]()), false},
		{"uint32 qualifies", hashesAsWord(kindOf[uint32]()), true},
		{"int32 qualifies", hashesAsWord(kindOf[int32]()), true},
		{"a type defined on int32 qualifies", hashesAsWord(kindOf[hashTestID32]()), true},
		{"float32 does not", hashesAsWord(kindOf[float32]()), false},
		{"a four-byte array does not", hashesAsWord(kindOf[[4]byte]()), false},
		{"uint16 does not", hashesAsWord(kindOf[uint16]()), false},
		{"uintptr qualifies", hashesAsWord(kindOf[uintptr]()), true},
		{"a pointer qualifies", hashesAsWord(kindOf[*int]()), true},
		{"unsafe.Pointer qualifies", hashesAsWord(kindOf[unsafe.Pointer]()), true},
		{"a channel qualifies", hashesAsWord(kindOf[chan int]()), true},
		{"a struct around a pointer does not", hashesAsWord(kindOf[struct{ p *int }]()), false},
		{"an interface does not", hashesAsWord(kindOf[any]()), false},
		{"string does not", hashesAsWord(kindOf[string]()), false},
	} {
		t.Run(tc.name, func(t *testing.T) { require.Equal(t, tc.want, tc.got) })
	}
}

// TestHashesAsFloatOnlyForFloats makes sure every type of float takes the
// shortcut that knows about -0.0 and NaN, and nothing else does: an integer
// hashed as a float would lose no element but collide on some.
//
// It belongs to the choice of hash Set3 makes at construction, next to
// hashesAsWord.
//
// It asserts the decision for the floats, a type defined on one, and types
// around or as wide as a float.
func TestHashesAsFloatOnlyForFloats(t *testing.T) {
	type wrapped struct{ F float64 }
	for _, tc := range []struct {
		name      string
		got, want bool
	}{
		{"float64 qualifies", hashesAsFloat(kindOf[float64]()), true},
		{"float32 qualifies", hashesAsFloat(kindOf[float32]()), true},
		{"a type defined on float64 qualifies", hashesAsFloat(kindOf[hashTestFloat]()), true},
		{"a struct around a float64 does not", hashesAsFloat(kindOf[wrapped]()), false},
		{"complex64 does not", hashesAsFloat(kindOf[complex64]()), false},
		{"uint64 does not", hashesAsFloat(kindOf[uint64]()), false},
		{"int32 does not", hashesAsFloat(kindOf[int32]()), false},
		{"an interface does not", hashesAsFloat(kindOf[any]()), false},
	} {
		t.Run(tc.name, func(t *testing.T) { require.Equal(t, tc.want, tc.got) })
	}
}

// TestLongStringsHaveTheirOwnHash makes sure a set of strings takes the hash
// that is fastest for the length of each, and that no other element type is
// ever read as a string.
//
// Set3 hashes strings of more than maxShortString bytes with
// hashing.HashLongString and all others through its function value.
//
// It checks which sets have the shortcut, and on which side of the limit
// strings around it fall.
func TestLongStringsHaveTheirOwnHash(t *testing.T) {
	require.True(t, Empty[string]().stringKey)
	require.True(t, Empty[hashTestString]().stringKey)
	require.True(t, Empty[string]().Clone().stringKey)
	require.False(t, Empty[any]().stringKey, "an interface is as wide as a string")
	require.False(t, Empty[complex128]().stringKey)
	require.False(t, Empty[[2]uint64]().stringKey)
	require.False(t, Empty[struct{ s string }]().stringKey, "structs keep their generated hash")
	for n, want := range map[int]bool{0: false, 1: false, maxShortString: false, maxShortString + 1: true} {
		s := strings.Repeat("x", n)
		require.Equal(t, want, isLongString(unsafe.Pointer(&s)), "%d bytes", n) //nolint:gosec
	}
}

// checkCompaction fills a set to its limit, so that removing every third
// element is bound to leave tombstones, reclaims them and checks membership.
func checkCompaction[T comparable](t *testing.T, key func(int) T) {
	t.Helper()
	const n = 2000
	s := EmptyWithCapacity[T](n)
	for i := range n {
		s.Add(key(i))
	}
	for i := 0; i < n; i += 3 {
		s.Remove(key(i))
	}
	for i := 1; i < n && s.dead == 0; i += 3 { // a removal may have compacted just now
		s.Remove(key(i))
		s.Add(key(i))
	}
	require.NotZero(t, s.dead, "the compaction has something to do")
	s.compactInPlace()
	for i := range n {
		require.Equal(t, i%3 != 0, s.Contains(key(i)), "element %d after the compaction", i)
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
	checkCompaction(t, key)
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
// Set3 hashes pointers, integers and floats of 64 and 32 bits inline and every other type through a function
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
	pointees, channels := make([]int, 6000), make([]chan int, 6000)
	for i := range channels {
		channels[i] = make(chan int)
	}
	t.Run("pointer", func(t *testing.T) { checkHashPath(t, func(i int) *int { return &pointees[i] }) })
	t.Run("channel", func(t *testing.T) { checkHashPath(t, func(i int) chan int { return channels[i] }) })
	t.Run("uintptr", func(t *testing.T) { checkHashPath(t, func(i int) uintptr { return uintptr(i) * 4096 }) }) //nolint:gosec
	t.Run("float32", func(t *testing.T) { checkHashPath(t, func(i int) float32 { return float32(i) / 7 }) })
	t.Run("four-byte array", func(t *testing.T) {
		checkHashPath(t, func(i int) [4]byte { return [4]byte{byte(i), byte(i >> 8), 7, 9} }) //nolint:gosec
	})
	t.Run("any", func(t *testing.T) { checkHashPath(t, func(i int) any { return i }) })
	t.Run("short and long strings", func(t *testing.T) {
		checkHashPath(t, func(i int) string { return strconv.Itoa(i) + strings.Repeat("x", i%300) + "/" + strconv.Itoa(i) })
	})
	t.Run("type defined on string", func(t *testing.T) {
		checkHashPath(t, func(i int) hashTestString {
			return hashTestString(strings.Repeat("x", maxShortString-3+i%8) + strconv.Itoa(i%8) + "/" + strconv.Itoa(i))
		})
	})
	t.Run("sixteen-byte struct", func(t *testing.T) {
		checkHashPath(t, func(i int) [2]uint64 { return [2]uint64{uint64(i), 1 << 40} }) //nolint:gosec
	})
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
// It asserts zero allocations for integers, floats and pointers, which are
// hashed without a pointer, and for strings and structs, which are not.
func TestOperationsDoNotAllocateForTheHash(t *testing.T) {
	type small struct{ a, b uint32 }
	type large struct {
		A [8]uint64
		F float64
	}
	t.Run("uint64", func(t *testing.T) { checkNoAllocs[uint64](t, 1, 2) })
	t.Run("uint32", func(t *testing.T) { checkNoAllocs[uint32](t, 1, 2) })
	t.Run("pointer", func(t *testing.T) { checkNoAllocs(t, new(int), new(int)) })
	t.Run("string", func(t *testing.T) { checkNoAllocs(t, "present", "absent") })
	long := strings.Repeat("x", 2*maxShortString)
	t.Run("long string", func(t *testing.T) { checkNoAllocs(t, long, long+"y") })
	t.Run("float64", func(t *testing.T) { checkNoAllocs(t, 1.5, 2.5) })
	t.Run("float32", func(t *testing.T) { checkNoAllocs[float32](t, 1.5, 2.5) })
	t.Run("eight-byte struct", func(t *testing.T) { checkNoAllocs(t, small{a: 1}, small{b: 1}) })
	t.Run("large struct", func(t *testing.T) { checkNoAllocs(t, large{F: 1}, large{F: 2}) })
}

// checkFloatSpecials requires a set to hold one zero and one NaN, whichever of
// them it was given, through growing, compacting and removing.
func checkFloatSpecials[T float32 | float64](t *testing.T, negZero, nan, otherNaN T) {
	t.Helper()
	s := From(0, nan)
	s.Add(negZero)
	s.Add(otherNaN)
	require.Equal(t, uint32(2), s.Size())
	for i := range 1000 {
		s.Add(T(i + 1))
	}
	for i := range 900 {
		require.True(t, s.Remove(T(i+1)))
	}
	s.compactInPlace()
	s.Rehash()
	for _, x := range []T{0, negZero, nan, otherNaN} {
		require.True(t, s.Contains(x), "%v", x)
	}
	require.True(t, s.Remove(negZero))
	require.True(t, s.Remove(otherNaN))
	require.False(t, s.Contains(0))
	require.False(t, s.Contains(nan))
	require.Equal(t, uint32(100), s.Size())
}

// TestFloatSetsHoldOneZeroAndOneNaN makes sure a set of floats treats -0.0 as
// 0.0 and every NaN as the same element, so that neither is stored twice nor
// lost.
//
// Set3 hashes floats inline from their bits, where these values look different
// and have to be folded together first.
//
// For float64 and float32 it adds both zeros and two different NaNs, grows and
// shrinks the set, and looks each up and removes it by its other form.
func TestFloatSetsHoldOneZeroAndOneNaN(t *testing.T) {
	t.Run("float64", func(t *testing.T) {
		checkFloatSpecials(t, math.Copysign(0, -1), math.NaN(), math.Float64frombits(0xfff8000000000123))
	})
	t.Run("float32", func(t *testing.T) {
		checkFloatSpecials(t, float32(math.Copysign(0, -1)), float32(math.NaN()), math.Float32frombits(0xffc00123))
	})
}

// kindOf is what setUp asks once for a set of T.
func kindOf[T any]() reflect.Kind { return reflect.TypeFor[T]().Kind() }
