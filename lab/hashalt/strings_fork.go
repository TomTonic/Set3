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

// Why does it slow short strings down that StringMaphash may call another hash
// for long ones? StringPar asks for the length too, so it cannot be the
// question. The two hashes here take the answer apart: up to 48 bytes both
// compute what StringPar computes and ask for the length in its order, unlike
// StringMaphash, which asks for long strings first.
//
//	StringForkLast     may call, so the compiler gives it a stack frame and a
//	                   check that the stack has room, both at its very start
//	StringForkNosplit  the same without that check
//
// TestRtcompare_StringFork in lab/inlining compares them. Package forkstr there
// asks outside of the hash instead.

// StringForkLast is StringPar with hash/maphash for strings over 48 bytes.
func StringForkLast(q unsafe.Pointer, seed uint64) uint64 {
	s := *(*string)(q)
	n := len(s)
	p := unsafe.Pointer(unsafe.StringData(s)) //nolint:gosec
	k0, k1 := seed^hashing.P0, seed^hashing.P1
	if n <= 16 {
		var a, b uint64
		switch {
		case n >= 8:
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
	return maphash.Comparable(hashing.SeedToMaphashSeed(seed), s)
}

// StringForkNosplit is StringForkLast without the check for stack space.
//
//go:nosplit
func StringForkNosplit(q unsafe.Pointer, seed uint64) uint64 {
	s := *(*string)(q)
	n := len(s)
	p := unsafe.Pointer(unsafe.StringData(s)) //nolint:gosec
	k0, k1 := seed^hashing.P0, seed^hashing.P1
	if n <= 16 {
		var a, b uint64
		switch {
		case n >= 8:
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
	return maphash.Comparable(hashing.SeedToMaphashSeed(seed), s)
}
