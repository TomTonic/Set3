//go:build set3lab

package hashing

// MakeRuntimeHasherWith builds a RuntimeHasher that calls fn instead of the
// function MakeRuntimeHasher would choose for K.
//
// fn is the hash routine under test; it must honour the HashFunction contract
// (equal values hash equally, the pointer is not retained), or the set built
// on it silently loses elements. seed is passed to fn on every call, exactly as
// for a production hasher, and a set reseeds it on a growing rehash.
//
// Returns a hasher ready to be placed in a set; there is no error case.
//
// It exists so that lab/ can compare hash candidates inside a real Set3 rather
// than in a loop of its own: every candidate is reached through the same
// indirect call the production hasher is, so a comparison measures the hash
// bodies and nothing else. It is compiled only with the set3lab build tag and
// is not part of the library's API. See set3.EmptyWithCapacityAndHashFunction
// for the constructor that uses it.
func MakeRuntimeHasherWith[K comparable](fn HashFunction, seed uint64) RuntimeHasher[K] {
	return RuntimeHasher[K]{Seed: seed, fn: fn}
}
