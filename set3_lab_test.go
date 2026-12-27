//go:build set3lab

package set3

import (
	"testing"
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
	"github.com/stretchr/testify/require"
)

// TestEmptyWithCapacityAndHashFunctionUsesTheGivenFunction verifies that a set
// built for a hash comparison really hashes with the candidate it was given,
// and keeps every element through growth and removal while doing so.
//
// This is lab tooling for comparing hash candidates inside the real table:
// a comparison is only meaningful if the candidate is actually the one being
// called, on every path — insertion, lookup, removal and the rehash that a
// growing set performs.
//
// It counts the calls a wrapped candidate receives across a fill that forces
// several rehashes, checks membership of every inserted and every absent key,
// removes half the keys and checks again.
func TestEmptyWithCapacityAndHashFunctionUsesTheGivenFunction(t *testing.T) {
	calls := 0
	candidate := func(p unsafe.Pointer, seed uint64) uint64 {
		calls++
		return hashing.Splitmix64(*(*uint64)(p) ^ seed)
	}

	s := EmptyWithCapacityAndHashFunction[uint64](8, candidate)
	const n = 5000
	for i := range uint64(n) {
		s.Add(i * 7)
	}
	require.Equal(t, uint32(n), s.Size())
	require.Greater(t, calls, n, "the candidate must be called for every insertion and again on rehash")

	before := calls
	for i := range uint64(n) {
		require.True(t, s.Contains(i*7))
		require.False(t, s.Contains(i*7+1))
	}
	require.Equal(t, before+2*n, calls, "every lookup must go through the candidate")

	for i := uint64(0); i < n; i += 2 {
		s.Remove(i * 7)
	}
	for i := range uint64(n) {
		require.Equal(t, i%2 == 1, s.Contains(i*7))
	}
}

// TestEmptyWithCapacityAndHashFunctionSeedsLikeProduction verifies that a hash
// candidate under comparison sees the same seeding a production hasher does:
// a random seed from the start, and a fresh one when the set grows.
//
// This is lab tooling for comparing hash candidates inside the real table. A
// candidate that was always handed the same seed would be measured under
// conditions the library never produces, and a weakness that the reseed on
// growth exists to dissolve would go unnoticed.
//
// It records the seeds a candidate receives while a set grows past its initial
// capacity, and expects a non-zero seed and more than one distinct seed.
func TestEmptyWithCapacityAndHashFunctionSeedsLikeProduction(t *testing.T) {
	seeds := map[uint64]struct{}{}
	candidate := func(p unsafe.Pointer, seed uint64) uint64 {
		seeds[seed] = struct{}{}
		return hashing.Splitmix64(*(*uint64)(p) ^ seed)
	}

	s := EmptyWithCapacityAndHashFunction[uint64](8, candidate)
	for i := range uint64(1000) {
		s.Add(i)
	}
	require.NotContains(t, seeds, uint64(0))
	require.Greater(t, len(seeds), 1, "a growing rehash must hand the candidate a new seed")
}
