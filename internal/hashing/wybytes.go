package hashing

import (
	"math/bits"
	"unsafe"
)

// The byte-oriented hash, ported from the wyhash-derived routine in the Go
// runtime.
//
// # Where this comes from
//
// It is a specialization of memHashFallback in the standard library's
// internal/runtime/maps (runtime_fallback.go), the routine that hashes every
// key of every Go map on platforms without an assembly hasher. That routine is
// in turn the Go authors' adaptation of wyhash
// (https://github.com/wangyi-fudan/wyhash). The arithmetic below is theirs: the
// loop structure, the overlapping reads and the final mixing step are unchanged,
// and M5, P0..P3 are wyhash's constants.
//
// The specializations are:
//
//   - Native endianness only. The library hashes in memory for one process
//     family; nothing here is a wire format, and byte-order handling would put
//     a branch in the hot path for no benefit.
//   - The four secret words come from Set3's per-set seed as seed^P0, seed^P1 and
//     two rotations of it (laneKey2, laneKey3) rather than from a process-global
//     random array. See "the secret" below —
//     this is the one place where the substitution matters.
//   - Inputs of 17 to 48 bytes are mixed side by side. The reference chains
//     their sixteen-byte rounds; here each has a secret of its own, the
//     products are XORed and one more mix follows, as the reference itself does
//     with its lanes past 48 bytes. It passes SMHasher and the spread tests in
//     lab/hashquality, and lookups of strings of 20 and 40 bytes got 7 to 16 %
//     faster; lab/hashalt keeps the chained form as StringChained.
//   - The hot fixed sizes have straight-line entry points in hashgen.go. They
//     are the same arithmetic with the length pinned, and a test holds each of
//     them equal to what the generic path computes.
//
// An earlier version of this file was a hash of the author's own design that
// borrowed wyhash's shape without being wyhash. It was faster still, and it was
// wrong in three ways that the tests in wybytes_test.go now pin permanently.
// A library's hash should be one that many people have already tried to break.
//
// # The secret, and why it is derived from the seed
//
// Mix is a widening multiply, so it returns zero whenever either operand is
// zero. Every operand here is an input word XORed with a secret word, which
// means a key whose first word equals that secret zeroes the first mix, and the
// final mix of zero is zero — every such key hashes alike no matter what the
// rest of it holds. wyhash has this property, the Go runtime's routine has it,
// and this one has it.
//
// What makes it harmless is that the secret is not public. The Go runtime draws
// hashkey[] from the operating system at startup; Set3 draws a random seed per
// set and draws a fresh one whenever a rehash is triggered by a collision
// pattern. Deriving the four secret words from that seed keeps the property
// that matters — an attacker who does not know the seed cannot construct the
// erasing key, and one who guesses right for one set is wrong for the next.
//
// Two of the four words, seed^P0 and seed^P1, differ by a public constant. They
// meet only as the two factors of one product, where that lets an attacker
// make pairs of colliding keys, by exchanging and adjusting the two words, but no
// larger family. Secrets of lanes that are XORed must not differ so, see
// laneKey2. Four independent random words would be stronger, and the reason
// this does not use them is that a HashFunction receives one uint64 and
// widening that signature would touch every routine in the package. Nothing
// here claims to resist an attacker who already knows the seed.
//
// TestNoSeedIndependentErasure, TestLanesDoNotCancel and
// TestErasureDoesNotSurviveAReseed hold the part of this that is actually
// load-bearing.

// read8 and read4 load an unaligned word at an offset. Go's own map hashing
// reads unaligned on every architecture it supports, which is what makes this
// portable in practice. Every call site is bounded by the caller's length
// check, and TestHashReadsExactlyTheInput walks each boundary.
func read8(p unsafe.Pointer, off int) uint64 {
	return *(*uint64)(unsafe.Add(p, off)) //nolint:gosec
}

func read4(p unsafe.Pointer, off int) uint64 {
	return uint64(*(*uint32)(unsafe.Add(p, off))) //nolint:gosec
}

// wyFinal is the two mixing steps an input of up to 16 bytes, or of more than
// 48, ends in: mix(m5^s, mix(a^secret1, b^seed)).
func wyFinal(a, b uint64, s int, k1, seed uint64) uint64 {
	return Mix(M5^uint64(s), Mix(a^k1, b^seed)) //nolint:gosec
}

// laneKey2 and laneKey3 are the secrets of the second and third lane, whose
// products are XORed with that of the first. They rotate the seed because
// lanes whose secrets differ by a public constant cancel: with seed^P1 and
// seed^P2, the words (x, y) in the first lane and (x^P1^P2, y) in the second
// give the same product under every seed, and the hash no longer depends on x
// and y. TestLanesDoNotCancel holds this. The amounts are odd and the
// constants wyhash's; neither is tuned.
func laneKey2(seed uint64) uint64 { return bits.RotateLeft64(seed, 23) ^ P2 }

func laneKey3(seed uint64) uint64 { return bits.RotateLeft64(seed, 41) ^ P3 }

// read3 reads an input of 1 to 3 bytes into one word.
func read3(p unsafe.Pointer, s int) uint64 {
	return uint64(*(*byte)(p)) | uint64(*(*byte)(unsafe.Add(p, s>>1)))<<8 | //nolint:gosec
		uint64(*(*byte)(unsafe.Add(p, s-1)))<<16 //nolint:gosec
}

// wyBlock hashes s bytes at p. It is the body behind every byte-oriented entry
// point in this package but HashString, which repeats it to save a call. A
// string, a byte slice and a fixed-size raw block holding the same bytes must
// hash alike; TestStringAndByteSliceAgree and
// TestFixedBlockHelpersAreTheGenericPath hold them to it.
func wyBlock(p unsafe.Pointer, s int, seed uint64) uint64 {
	k0, k1 := seed^P0, seed^P1
	if s <= 16 {
		var a, b uint64
		switch {
		case s >= 8:
			// The first word and the last word, the same at 8 bytes and
			// overlapping up to 15. The two together cover every byte, which is
			// what removes the byte-at-a-time tail.
			a, b = read8(p, 0), read8(p, s-8)
		case s >= 4:
			a, b = read4(p, 0), read4(p, s-4)
		case s > 0:
			a = read3(p, s)
		default:
			// The reference returns the seeded accumulator untouched. There is one
			// empty key, and what matters is that its hash moves with the seed:
			// the routine this replaced returned zero for every seed, which is
			// precisely what a reseed cannot fix.
			return k0
		}
		return wyFinal(a, b, s, k1, k0)
	}
	if s <= 48 {
		// The first and the last sixteen bytes and, past 32, the second sixteen,
		// each under a secret of its own and none waiting for another.
		h := Mix(read8(p, 0)^k1, read8(p, 8)^k0) ^ Mix(read8(p, s-16)^laneKey2(seed), read8(p, s-8)^k0)
		if s > 32 {
			h ^= Mix(read8(p, 16)^laneKey3(seed), read8(p, 24)^k0)
		}
		return Mix(M5^uint64(s), h) //nolint:gosec
	}
	// Three independent lanes over 48-byte strides. This is the part that keeps
	// long keys off a serial dependency chain: the three mixes in a round do not
	// depend on one another.
	l, s1, s2 := s, k0, k0
	for ; l > 48; l -= 48 {
		k0 = Mix(read8(p, 0)^k1, read8(p, 8)^k0)
		s1 = Mix(read8(p, 16)^laneKey2(seed), read8(p, 24)^s1)
		s2 = Mix(read8(p, 32)^laneKey3(seed), read8(p, 40)^s2)
		p = unsafe.Add(p, 48) //nolint:gosec
	}
	k0 ^= s1 ^ s2
	for ; l > 16; l -= 16 {
		k0 = Mix(read8(p, 0)^k1, read8(p, 8)^k0)
		p = unsafe.Add(p, 16) //nolint:gosec
	}
	// Whatever the loop left is covered by the last sixteen bytes, which overlap
	// back into what it already read.
	return wyFinal(read8(p, l-16), read8(p, l-8), s, k1, k0)
}
