package hashing

import (
	"reflect"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/require"
)

type (
	cachedPlain  struct{ A, B uint64 }
	cachedMixed  struct{ A, B float64 }
	cachedString struct {
		Name string
		ID   int64
	}
	cachedAny struct {
		V any
		N int64
	}
)

// TestHashIsChosenOncePerType makes sure that a program creating many small sets
// of one struct type does not pay for examining that type every time, and that
// two types never get each other's hash.
//
// This covers MakeRuntimeHasher, which every new set asks for its hash. The hash
// of a struct or an array depends on its memory layout alone, so the choice is
// kept per type.
//
// It asks for the hashes of four types that need different kinds of hash, two
// of them of the same size, compares each with a choice made afresh, and
// requires that asking again allocates nothing.
func TestHashIsChosenOncePerType(t *testing.T) {
	requireChosenOnce(t, cachedPlain{1, 2})
	requireChosenOnce(t, cachedMixed{1, 2})
	requireChosenOnce(t, cachedString{"one", 2})
	requireChosenOnce(t, cachedAny{"one", 2})
	requireChosenOnce(t, [5]uint16{1, 2, 3, 4, 5})
}

func requireChosenOnce[K comparable](t *testing.T, key K) {
	t.Helper()
	const seed = 12345
	hash := func(fn HashFunction) uint64 { return fn(unsafe.Pointer(&key), seed) } //nolint:gosec
	want := hash(hashByLayout[K](reflect.TypeFor[K]()))
	for range 3 {
		require.Equal(t, want, hash(MakeRuntimeHasher[K](seed).Func()), "%T", key)
	}
	require.Zero(t, testing.AllocsPerRun(100, func() { MakeRuntimeHasher[K](seed) }), "%T", key)
}
