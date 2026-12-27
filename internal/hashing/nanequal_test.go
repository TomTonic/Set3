package hashing

import (
	"math"
	"reflect"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/require"
)

// Two NaNs with different payloads and signs. Go's == treats every NaN as
// unequal to everything; a set must treat them all as one value.
var (
	nan64a = math.NaN()
	nan64b = math.Float64frombits(0xfff8_0000_0000_0001)
	nan32a = float32(math.NaN())
	nan32b = math.Float32frombits(0xffc0_0001)
	negZ64 = math.Copysign(0, -1)
	negZ32 = float32(math.Copysign(0, -1))
)

type nqCelsius float64

type nqPair struct{ X, Y float64 }

type nqPadded struct {
	A int8
	F float64
}

type nqTagged struct {
	S string
	F float32
}

type nqNested struct {
	ID  uint32
	In  nqPair
	Arr [2]float32
}

type nqBlank struct {
	F float64
	_ int64
}

type nqComplexes struct {
	N  int32
	C1 complex64
	C2 complex128
}

type nqNoFloat struct {
	A int64
	S string
}

// nqCase is one pair of values, the answer a set needs for it, and whether the
// pair must hash alike.
type nqCase[K comparable] struct {
	name  string
	a, b  K
	equal bool
}

// checkNaNEqual runs cases against MakeNaNEqual and MakeRuntimeHasher for one
// type: the equality must give the expected answer, and every pair it calls
// equal must also hash equal, which is what lets a set find the stored value.
func checkNaNEqual[K comparable](t *testing.T, cases []nqCase[K]) {
	t.Helper()
	eq := MakeNaNEqual[K]()
	require.NotNil(t, eq, "a type with a float component needs NaN-aware equality")
	h := MakeRuntimeHasher[K](0x243f6a8885a308d3)
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			a, b := c.a, c.b
			got := c.a == c.b || eq(unsafe.Pointer(&a), unsafe.Pointer(&b))
			require.Equal(t, c.equal, got)
			if got {
				require.Equal(t, h.Hash(c.a), h.Hash(c.b), "values a set treats as equal must hash alike")
			}
		})
	}
}

// TestNaNEqualTreatsEveryNaNAsOneValue verifies that a set's notion of
// equality lets it find a NaN it holds, whatever the NaN's bit pattern and
// wherever it sits inside the element.
//
// This covers MakeNaNEqual in the hashing package, which completes Go's == for
// element types that hold floats. The hashers already canonicalize NaN and
// -0/+0; equality has to agree with them, or a set stores a fresh copy of a
// NaN on every Add and piles all of them into one probe chain.
//
// For bare floats, named floats, complex numbers, structs with padding, blank
// fields, strings, complex fields and nested arrays it asserts: NaNs of different payloads are
// equal, NaN is not equal to a number, a difference in any non-float field
// still makes values unequal, -0 equals +0, and every pair reported equal
// hashes equal.
func TestNaNEqualTreatsEveryNaNAsOneValue(t *testing.T) {
	t.Run("float64", func(t *testing.T) {
		checkNaNEqual(t, []nqCase[float64]{
			{"same NaN", nan64a, nan64a, true},
			{"NaNs of different payload and sign", nan64a, nan64b, true},
			{"NaN and a number differ", nan64a, 1, false},
			{"minus zero equals zero", negZ64, 0, true},
			{"different numbers differ", 1, 2, false},
		})
	})
	t.Run("float32", func(t *testing.T) {
		checkNaNEqual(t, []nqCase[float32]{
			{"NaNs of different payload and sign", nan32a, nan32b, true},
			{"NaN and a number differ", nan32a, 1, false},
			{"minus zero equals zero", negZ32, 0, true},
		})
	})
	t.Run("named float64", func(t *testing.T) {
		checkNaNEqual(t, []nqCase[nqCelsius]{
			{"NaNs are equal", nqCelsius(nan64a), nqCelsius(nan64b), true},
			{"NaN and a number differ", nqCelsius(nan64a), 0, false},
		})
	})
	t.Run("complex128", func(t *testing.T) {
		checkNaNEqual(t, []nqCase[complex128]{
			{"NaN in both parts", complex(nan64a, nan64b), complex(nan64b, nan64a), true},
			{"NaN in the real part only", complex(nan64a, 1), complex(nan64b, 1), true},
			{"imaginary parts differ", complex(nan64a, 1), complex(nan64a, 2), false},
			{"NaN in one part against a number", complex(nan64a, 1), complex(1, 1), false},
		})
	})
	t.Run("complex64", func(t *testing.T) {
		checkNaNEqual(t, []nqCase[complex64]{
			{"NaN in the imaginary part", complex(1, nan32a), complex(1, nan32b), true},
			{"real parts differ", complex(1, nan32a), complex(2, nan32a), false},
		})
	})
	t.Run("struct of two floats", func(t *testing.T) {
		checkNaNEqual(t, []nqCase[nqPair]{
			{"NaN in one field", nqPair{nan64a, 1}, nqPair{nan64b, 1}, true},
			{"NaN in both fields", nqPair{nan64a, nan64a}, nqPair{nan64b, nan64b}, true},
			{"the other field differs", nqPair{nan64a, 1}, nqPair{nan64a, 2}, false},
			{"minus zero in a field", nqPair{negZ64, nan64a}, nqPair{0, nan64b}, true},
		})
	})
	t.Run("struct with padding", func(t *testing.T) {
		checkNaNEqual(t, []nqCase[nqPadded]{
			{"NaN field, same int", nqPadded{7, nan64a}, nqPadded{7, nan64b}, true},
			{"NaN field, different int", nqPadded{7, nan64a}, nqPadded{8, nan64a}, false},
		})
	})
	t.Run("struct with a string", func(t *testing.T) {
		checkNaNEqual(t, []nqCase[nqTagged]{
			{"same string, NaN", nqTagged{"k", nan32a}, nqTagged{"k", nan32b}, true},
			{"different string, NaN", nqTagged{"k", nan32a}, nqTagged{"j", nan32a}, false},
		})
	})
	t.Run("nested struct and array", func(t *testing.T) {
		checkNaNEqual(t, []nqCase[nqNested]{
			{"NaNs deep inside", nqNested{1, nqPair{nan64a, 2}, [2]float32{3, nan32a}}, nqNested{1, nqPair{nan64b, 2}, [2]float32{3, nan32b}}, true},
			{"array element differs", nqNested{1, nqPair{nan64a, 2}, [2]float32{3, nan32a}}, nqNested{1, nqPair{nan64a, 2}, [2]float32{4, nan32a}}, false},
			{"leading int differs", nqNested{1, nqPair{nan64a, 2}, [2]float32{3, 4}}, nqNested{2, nqPair{nan64a, 2}, [2]float32{3, 4}}, false},
		})
	})
	t.Run("array of floats", func(t *testing.T) {
		checkNaNEqual(t, []nqCase[[3]float64]{
			{"NaN in every element", [3]float64{nan64a, nan64a, nan64a}, [3]float64{nan64b, nan64b, nan64b}, true},
			{"one element differs", [3]float64{nan64a, 1, 2}, [3]float64{nan64a, 1, 3}, false},
		})
	})
	t.Run("struct with complex fields", func(t *testing.T) {
		checkNaNEqual(t, []nqCase[nqComplexes]{
			{"NaN parts in both complexes", nqComplexes{1, complex(nan32a, 2), complex(3, nan64a)}, nqComplexes{1, complex(nan32b, 2), complex(3, nan64b)}, true},
			{"complex64 part differs", nqComplexes{1, complex(nan32a, 2), complex(3, 4)}, nqComplexes{1, complex(nan32a, 5), complex(3, 4)}, false},
			{"complex128 part differs", nqComplexes{1, complex(1, 2), complex(nan64a, 4)}, nqComplexes{1, complex(1, 2), complex(nan64a, 6)}, false},
		})
	})
	t.Run("struct with a blank field", func(t *testing.T) {
		checkNaNEqual(t, []nqCase[nqBlank]{
			{"NaN field", nqBlank{F: nan64a}, nqBlank{F: nan64b}, true},
		})
	})
}

// TestNaNEqualIsNilWhereEqualsIsEnough verifies that element types without a
// float component keep Go's == as their only equality and pay nothing for the
// NaN handling.
//
// This covers MakeNaNEqual in the hashing package. A set skips the extra
// comparison entirely when it is nil, so returning a function for a type that
// cannot hold a NaN would add a call to every false H2 match for no reason.
//
// It asks for the equality of integer, string, bool, pointer, byte-array,
// float-free struct and interface types and expects nil for each.
func TestNaNEqualIsNilWhereEqualsIsEnough(t *testing.T) {
	require.Nil(t, MakeNaNEqual[int]())
	require.Nil(t, MakeNaNEqual[uint8]())
	require.Nil(t, MakeNaNEqual[string]())
	require.Nil(t, MakeNaNEqual[bool]())
	require.Nil(t, MakeNaNEqual[*int]())
	require.Nil(t, MakeNaNEqual[[16]byte]())
	require.Nil(t, MakeNaNEqual[nqNoFloat]())
	require.Nil(t, MakeNaNEqual[struct{}]())
	require.Nil(t, MakeNaNEqual[any]())
	require.Nil(t, MakeNaNEqual[struct {
		F float64
		I any
	}](), "types the generator refuses are hashed by maphash, which hashes NaN randomly")
	require.Nil(t, GenerateNaNEqualFunction(nil))
}

// TestNaNEqualIsCachedPerType verifies that asking for a type's equality twice
// does not analyse the type twice.
//
// This covers the cache behind GenerateNaNEqualFunction in the hashing
// package, which every new set consults; analysing a struct's layout through
// reflection on each construction would make small sets expensive to create.
//
// It requests the equality of one type twice and expects the same function,
// and requests a float-free type twice and expects nil both times.
func TestNaNEqualIsCachedPerType(t *testing.T) {
	typ := reflect.TypeFor[nqNested]()
	first := GenerateNaNEqualFunction(typ)
	second := GenerateNaNEqualFunction(typ)
	require.NotNil(t, first)
	require.Equal(t, reflect.ValueOf(first).Pointer(), reflect.ValueOf(second).Pointer())

	none := reflect.TypeFor[nqNoFloat]()
	require.Nil(t, GenerateNaNEqualFunction(none))
	require.Nil(t, GenerateNaNEqualFunction(none))
}
