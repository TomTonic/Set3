//go:build set3lab

package set3

import "github.com/TomTonic/Set3/internal/hashing"

// EmptyWithCapacityAndHashFunction creates an empty Set3 exactly as
// EmptyWithCapacity does, but hashing its elements with fn instead of the
// function hashing.MakeRuntimeHasher would pick for T.
//
// initialCapacity has the same meaning as for EmptyWithCapacity. fn must
// satisfy the hashing.HashFunction contract; a function that hashes equal
// values apart makes the set lose elements. The set's random seed is handed to
// fn on every call and renewed on a growing rehash, as in production.
//
// Returns a set that is ready to use; there is no error case.
//
// This is lab tooling, compiled only with the set3lab build tag: it lets the
// comparison suites under lab/ run hash candidates inside the real table, at
// the real load factor and through the same indirect call, so that two
// candidates differ in their hash body and in nothing else. It is not part of
// the library's API.
func EmptyWithCapacityAndHashFunction[T comparable](initialCapacity uint32, fn hashing.HashFunction) *Set3[T] {
	s := EmptyWithCapacity[T](initialCapacity)
	s.hash = fn
	s.wordKey, s.floatKey, s.stringKey = false, false, false // or some elements would never reach fn
	return s
}
