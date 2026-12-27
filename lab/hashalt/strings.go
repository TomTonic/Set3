//go:build set3lab

// Copyright 2024 TomTonic
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package hashalt

import (
	"math/bits"
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
)

// Candidates that were to replace the library's string hash, StringChained, each
// going one step further than the one before. StringPar won and is what
// hashing.HashString computes now.
//
//	StringFlat  the same hash in one function without calls, so that it needs no
//	            stack frame, with fewer length checks
//	StringPar   the words of 17 to 48 bytes mixed side by side, not in a chain
//	StringFold  as StringPar, without the second mixing step up to 32 bytes
//
//	StringSIMD  as StringPar up to 16 bytes, carry-less vector multiplication
//	            beyond; only in builds with GOEXPERIMENT=simd, see SIMDString
//
// StringFold is rejected and kept to show why the second step is there: with
// some seeds, strings that differ in few places pile up in a few groups or share
// their H2 value.
//
// All read exactly the bytes of the string and take their secrets from the
// seed, as hashing.HashString does. What they give up is checked by
// TestStringCandidatesSpreadLikeRandom in lab/hashquality and what they gain by
// TestRtcompare_StringCandidates in lab/inlining.

func load8(p unsafe.Pointer, off int) uint64 {
	return *(*uint64)(unsafe.Add(p, off)) //nolint:gosec
}

func load4(p unsafe.Pointer, off int) uint64 {
	return uint64(*(*uint32)(unsafe.Add(p, off))) //nolint:gosec
}

func fold(a, b uint64) uint64 {
	hi, lo := bits.Mul64(a, b)
	return hi ^ lo
}

// tinyWord reads a string of 1 to 3 bytes into one word, as
// hashing.HashString does.
func tinyWord(p unsafe.Pointer, n int) uint64 {
	return uint64(*(*byte)(p)) | uint64(*(*byte)(unsafe.Add(p, n>>1)))<<8 | //nolint:gosec
		uint64(*(*byte)(unsafe.Add(p, n-1)))<<16 //nolint:gosec
}

// StringChained is what hashing.HashString was before StringPar replaced it:
// the words of 17 to 48 bytes in a chain, as in the Go runtime's
// memHashFallback, and a second call for the body. It is the baseline the
// candidates are measured against.
func StringChained(q unsafe.Pointer, seed uint64) uint64 {
	s := *(*string)(q)
	if len(s) == 0 {
		return chainedBlock(nil, 0, seed)
	}
	return chainedBlock(unsafe.Pointer(unsafe.StringData(s)), len(s), seed) //nolint:gosec
}

// chainedBlock is the body of StringChained.
func chainedBlock(p unsafe.Pointer, s int, seed uint64) uint64 {
	var a, b uint64
	k1 := seed ^ hashing.P1
	seed ^= hashing.P0

	switch {
	case s == 0:
		// The reference returns the seeded accumulator untouched. There is one
		// empty key, and what matters is that its hash moves with the seed:
		// the routine this replaced returned zero for every seed, which is
		// precisely what a reseed cannot fix.
		return seed
	case s < 4:
		a = uint64(*(*byte)(p))
		a |= uint64(*(*byte)(unsafe.Add(p, s>>1))) << 8 //nolint:gosec
		a |= uint64(*(*byte)(unsafe.Add(p, s-1))) << 16 //nolint:gosec
	case s == 4:
		a = load4(p, 0)
		b = a
	case s < 8:
		a = load4(p, 0)
		b = load4(p, s-4)
	case s == 8:
		a = load8(p, 0)
		b = a
	case s <= 16:
		// The first word and the last word, overlapping in the middle. For any
		// length in [8,16] the two together cover every byte, which is what
		// removes the byte-at-a-time tail.
		a = load8(p, 0)
		b = load8(p, s-8)
	default:
		l := s
		if l > 48 {
			// Three independent lanes over 48-byte strides. This is the part
			// that keeps long keys off a serial dependency chain: the three
			// mixes in a round do not depend on one another.
			// k1^hashing.P1 is the original seed, so these are seed^hashing.P2 and seed^hashing.P3
			// with the XOR of the two constants folded at compile time.
			k2, k3 := k1^hashing.P1^hashing.P2, k1^hashing.P1^hashing.P3
			seed1, seed2 := seed, seed
			for ; l > 48; l -= 48 {
				seed = fold(load8(p, 0)^k1, load8(p, 8)^seed)
				seed1 = fold(load8(p, 16)^k2, load8(p, 24)^seed1)
				seed2 = fold(load8(p, 32)^k3, load8(p, 40)^seed2)
				p = unsafe.Add(p, 48) //nolint:gosec
			}
			seed ^= seed1 ^ seed2
		}
		for ; l > 16; l -= 16 {
			seed = fold(load8(p, 0)^k1, load8(p, 8)^seed)
			p = unsafe.Add(p, 16) //nolint:gosec
		}
		// Whatever the loop left is covered by the last sixteen bytes, which
		// overlap back into what it already read.
		a = load8(p, l-16)
		b = load8(p, l-8)
	}

	return fold(hashing.M5^uint64(s), fold(a^k1, b^seed)) //nolint:gosec
}

// StringFlat returns what StringChained returns for the string at q under seed.
// TestStringFlatIsStringChained holds it to that.
func StringFlat(q unsafe.Pointer, seed uint64) uint64 {
	s := *(*string)(q)
	n := len(s)
	p := unsafe.Pointer(unsafe.StringData(s)) //nolint:gosec
	k0, k1 := seed^hashing.P0, seed^hashing.P1
	if n <= 16 {
		var a, b uint64
		switch {
		case n >= 8: // the two words are the same at 8 bytes and overlap up to 15
			a, b = load8(p, 0), load8(p, n-8)
		case n >= 4:
			a, b = load4(p, 0), load4(p, n-4)
		case n > 0:
			a = tinyWord(p, n)
		default:
			return k0
		}
		return fold(hashing.M5^uint64(n), fold(a^k1, b^k0)) //nolint:gosec
	}
	if n <= 48 {
		h := fold(load8(p, 0)^k1, load8(p, 8)^k0)
		if n > 32 {
			h = fold(load8(p, 16)^k1, load8(p, 24)^h)
		}
		return fold(hashing.M5^uint64(n), fold(load8(p, n-16)^k1, load8(p, n-8)^h)) //nolint:gosec
	}
	l, s1, s2 := n, k0, k0
	for ; l > 48; l -= 48 {
		k0 = fold(load8(p, 0)^k1, load8(p, 8)^k0)
		s1 = fold(load8(p, 16)^seed^hashing.P2, load8(p, 24)^s1)
		s2 = fold(load8(p, 32)^seed^hashing.P3, load8(p, 40)^s2)
		p = unsafe.Add(p, 48) //nolint:gosec
	}
	k0 ^= s1 ^ s2
	for ; l > 16; l -= 16 {
		k0 = fold(load8(p, 0)^k1, load8(p, 8)^k0)
		p = unsafe.Add(p, 16) //nolint:gosec
	}
	return fold(hashing.M5^uint64(n), fold(load8(p, l-16)^k1, load8(p, l-8)^k0)) //nolint:gosec
}

// laneKey is the secret of a lane whose product is XORed with those of others,
// as hashing.laneKey2 and laneKey3, which say why it rotates the seed.
func laneKey(seed uint64, rot int, c uint64) uint64 { return bits.RotateLeft64(seed, rot) ^ c }

// StringPar hashes the string at q under seed, with the multiplications for 17
// to 48 bytes independent of each other. Each pair of words has a secret of its
// own, so that exchanging two pairs changes the hash, and a different rotation
// of the seed in it, so that no two pairs can cancel under every seed.
func StringPar(q unsafe.Pointer, seed uint64) uint64 {
	s := *(*string)(q)
	n := len(s)
	p := unsafe.Pointer(unsafe.StringData(s)) //nolint:gosec
	k0, k1 := seed^hashing.P0, seed^hashing.P1
	if n <= 16 {
		var a, b uint64
		switch {
		case n >= 8: // the two words are the same at 8 bytes and overlap up to 15
			a, b = load8(p, 0), load8(p, n-8)
		case n >= 4:
			a, b = load4(p, 0), load4(p, n-4)
		case n > 0:
			a = tinyWord(p, n)
		default:
			return k0
		}
		return fold(hashing.M5^uint64(n), fold(a^k1, b^k0)) //nolint:gosec
	}
	if n <= 48 {
		h := fold(load8(p, 0)^k1, load8(p, 8)^k0) ^ fold(load8(p, n-16)^laneKey(seed, 23, hashing.P2), load8(p, n-8)^k0)
		if n > 32 {
			h ^= fold(load8(p, 16)^laneKey(seed, 41, hashing.P3), load8(p, 24)^k0)
		}
		return fold(hashing.M5^uint64(n), h) //nolint:gosec
	}
	l, s1, s2 := n, k0, k0
	for ; l > 48; l -= 48 {
		k0 = fold(load8(p, 0)^k1, load8(p, 8)^k0)
		s1 = fold(load8(p, 16)^laneKey(seed, 23, hashing.P2), load8(p, 24)^s1)
		s2 = fold(load8(p, 32)^laneKey(seed, 41, hashing.P3), load8(p, 40)^s2)
		p = unsafe.Add(p, 48) //nolint:gosec
	}
	k0 ^= s1 ^ s2
	for ; l > 16; l -= 16 {
		k0 = fold(load8(p, 0)^k1, load8(p, 8)^k0)
		p = unsafe.Add(p, 16) //nolint:gosec
	}
	return fold(hashing.M5^uint64(n), fold(load8(p, l-16)^k1, load8(p, l-8)^k0)) //nolint:gosec
}

// StringFold hashes the string at q under seed as StringPar does, but up to 32
// bytes takes the product of the words as the hash and mixes the length into a
// secret instead of multiplying again.
func StringFold(q unsafe.Pointer, seed uint64) uint64 {
	s := *(*string)(q)
	n := len(s)
	if n > 48 {
		return StringPar(q, seed)
	}
	p := unsafe.Pointer(unsafe.StringData(s)) //nolint:gosec
	k0, k1 := seed^hashing.P0, seed^hashing.P1
	if n <= 16 {
		var a, b uint64
		switch {
		case n >= 8: // the two words are the same at 8 bytes and overlap up to 15
			a, b = load8(p, 0), load8(p, n-8)
		case n >= 4:
			a, b = load4(p, 0), load4(p, n-4)
		case n > 0:
			a = tinyWord(p, n)
		default:
			return k0
		}
		return fold(a^k1, b^k0^hashing.M5*uint64(n)) //nolint:gosec
	}
	k0 ^= hashing.M5 * uint64(n) //nolint:gosec
	h := fold(load8(p, 0)^k1, load8(p, 8)^k0) ^ fold(load8(p, n-16)^seed^hashing.P2, load8(p, n-8)^k0)
	if n > 32 {
		h = fold(hashing.M5, h^fold(load8(p, 16)^seed^hashing.P3, load8(p, 24)^k0))
	}
	return h
}
