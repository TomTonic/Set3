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
	"hash/maphash"
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
)

// Candidates for strings longer than 48 bytes. Up to there both compute what
// StringPar, the hash of the library, does; beyond, Go's own AES hash is
// faster than it from about 100 bytes on.
//
//	StringMaphash  hands the string to hash/maphash, which uses the AES
//	               instructions where there are any. Its values change from one
//	               start of the program to the next.
//	StringWide     has seven lanes instead of three, in plain Go
//
// TestRtcompare_LongStrings in lab/inlining compares them.

// StringMaphash hashes the string at q under seed, with hash/maphash if it is
// longer than 48 bytes. The limit is as low as it can be so that measuring at
// several lengths shows where it should be.
//
// It calls maphash.Comparable, which reaches the map's hash of a string at
// once. maphash.String cuts the string into pieces of 128 bytes, which made it
// slower than StringPar at every length in a first look.
func StringMaphash(q unsafe.Pointer, seed uint64) uint64 {
	s := *(*string)(q)
	n := len(s)
	if n > 48 {
		return maphash.Comparable(hashing.SeedToMaphashSeed(seed), s)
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
		return fold(hashing.M5^uint64(n), fold(a^k1, b^k0)) //nolint:gosec
	}
	h := fold(load8(p, 0)^k1, load8(p, 8)^k0) ^ fold(load8(p, n-16)^laneKey(seed, 23, hashing.P2), load8(p, n-8)^k0)
	if n > 32 {
		h ^= fold(load8(p, 16)^laneKey(seed, 41, hashing.P3), load8(p, 24)^k0)
	}
	return fold(hashing.M5^uint64(n), h) //nolint:gosec
}

// The constants of StringWide's fourth to seventh lane are digits of pi.
const (
	wideC3 = 0x243f6a8885a308d3
	wideC4 = 0x13198a2e03707344
	wideC5 = 0xa4093822299f31d0
	wideC6 = 0x082efa98ec4e6c89
)

// block mixes the sixteen bytes at p+off under the secret k and the state s.
func block(p unsafe.Pointer, off int, k, s uint64) uint64 {
	return fold(load8(p, off)^k, load8(p, off+8)^s)
}

// StringWide hashes the string at q under seed with up to seven products that
// do not wait for each other. Up to 112 bytes it needs one round; beyond, seven
// lanes run over strides of 112 bytes, and what is left goes to the lanes in
// parallel too.
func StringWide(q unsafe.Pointer, seed uint64) uint64 {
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
	k2, k3 := laneKey(seed, 23, hashing.P2), laneKey(seed, 41, hashing.P3)
	k4, k5 := laneKey(seed, 7, wideC3), laneKey(seed, 14, wideC4)
	if n <= 112 {
		h := block(p, 0, k1, k0) ^ block(p, 16, k2, k0) ^ block(p, 32, k3, k0) ^ block(p, n-16, k4, k0)
		if n > 64 {
			h ^= block(p, 48, k5, k0)
			if n > 80 {
				h ^= block(p, 64, laneKey(seed, 31, wideC5), k0)
			}
			if n > 96 {
				h ^= block(p, 80, laneKey(seed, 53, wideC6), k0)
			}
		}
		return fold(hashing.M5^uint64(n), h) //nolint:gosec
	}
	k6, k7 := laneKey(seed, 31, wideC5), laneKey(seed, 53, wideC6)
	l, s1, s2, s3, s4, s5, s6 := n, k0, k0, k0, k0, k0, k0
	for ; l > 112; l -= 112 {
		k0 = block(p, 0, k1, k0)
		s1 = block(p, 16, k2, s1)
		s2 = block(p, 32, k3, s2)
		s3 = block(p, 48, k4, s3)
		s4 = block(p, 64, k5, s4)
		s5 = block(p, 80, k6, s5)
		s6 = block(p, 96, k7, s6)
		p = unsafe.Add(p, 112) //nolint:gosec
	}
	if l > 16 {
		k0 = block(p, 0, k1, k0)
	}
	if l > 32 {
		s1 = block(p, 16, k2, s1)
	}
	if l > 48 {
		s2 = block(p, 32, k3, s2)
	}
	if l > 64 {
		s3 = block(p, 48, k4, s3)
	}
	if l > 80 {
		s4 = block(p, 64, k5, s4)
	}
	if l > 96 {
		s5 = block(p, 80, k6, s5)
	}
	s6 = block(p, l-16, k7, s6)                             // overlaps back into what was read
	return fold(hashing.M5^uint64(n), k0^s1^s2^s3^s4^s5^s6) //nolint:gosec
}
