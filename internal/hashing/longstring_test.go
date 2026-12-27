package hashing

import (
	"strings"
	"testing"
	"unsafe"
)

// TestHashLongStringIsAHashOfTheContent makes sure a set finds a long string
// again whichever copy of it the caller holds, and that two sets do not order
// their strings alike.
//
// HashLongString is the hash package set3 uses for long strings instead of
// HashString.
//
// For lengths around its usual limit it requires equal hashes from two copies of a
// string, and different ones after a change of any byte or of the seed.
func TestHashLongStringIsAHashOfTheContent(t *testing.T) {
	hash := func(s string, seed uint64) uint64 { return HashLongString(unsafe.Pointer(&s), seed) }
	for _, n := range []int{0, 1, 127, 128, 129, 1000} {
		s := strings.Repeat("ab", n)[:n]
		if hash(s, 1) != hash(strings.Clone(s), 1) {
			t.Errorf("%d bytes: two copies of a string have different hashes", n)
		}
		if n > 0 && hash(s, 1) == hash(s, 3) {
			t.Errorf("%d bytes: the seed does not matter", n)
		}
		for i := range n {
			if other := s[:i] + "c" + s[i+1:]; hash(other, 1) == hash(s, 1) {
				t.Errorf("%d bytes: byte %d does not matter", n, i)
			}
		}
	}
}

// checkBlockRoutine requires K to be hashed as before by whatever routine is
// chosen for it, and requires that routine to be reached without the detour over
// HashAsByteArray if there is one for its size.
func checkBlockRoutine[K comparable](t *testing.T, k K, direct bool) {
	t.Helper()
	fn, p := MakeRuntimeHasher[K](7).Func(), unsafe.Pointer(&k)
	if got, want := fn(p, 7), HashAsByteArray[K](p, 7); got != want {
		t.Errorf("%T: hash %#x, HashAsByteArray gives %#x", k, got, want)
	}
	if got := fixedSizeByteBlockHasher(int(unsafe.Sizeof(k))) != nil; got != direct {
		t.Errorf("%T has a routine for its size: %v, want %v", k, got, direct)
	}
}

// TestBlockHashIsChosenOnce makes sure sets of plain structs and arrays keep
// their hashes although the routine for their size is now looked up once, when
// the set is made, and not for every element.
//
// MakeRuntimeHasher chooses the hash of every element type.
//
// It compares its choice with HashAsByteArray for each size with a routine of
// its own and for two without.
func TestBlockHashIsChosenOnce(t *testing.T) {
	checkBlockRoutine(t, [3]uint32{1, 2, 3}, true)
	checkBlockRoutine(t, struct{ a, b uint64 }{1, 2}, true)
	checkBlockRoutine(t, [5]uint32{1, 2, 3, 4, 5}, true)
	checkBlockRoutine(t, struct{ a, b, c uint64 }{1, 2, 3}, true)
	checkBlockRoutine(t, [7]uint32{1, 2, 3, 4, 5, 6, 7}, true)
	checkBlockRoutine(t, [4]uint64{1, 2, 3, 4}, true)
	checkBlockRoutine(t, [9]byte{1, 2, 3}, false)
	checkBlockRoutine(t, [5]uint64{1, 2, 3, 4, 5}, false)
}
