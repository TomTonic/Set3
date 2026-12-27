//go:build set3lab && goexperiment.simd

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
	"simd/archsimd"
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
)

// SIMDString returns StringSIMD, or nil where it was not built or cannot run.
// It needs a build with GOEXPERIMENT=simd for arm64 and a processor with the
// PMULL instruction.
func SIMDString() hashing.HashFunction {
	if !archsimd.ARM64.PMULL() {
		return nil
	}
	return StringSIMD
}

// multipliers make the key of each block out of the seed. The keys must differ,
// or exchanging two blocks would not change the hash, and differ by something
// secret: were they only the seed XORed with constants, the products of two equal
// blocks would cancel but for a part that does not depend on the seed, and a
// string of repeated blocks would collide with others under every seed. They are
// digits of pi because no XOR of some of them may be zero either.
var multipliers = [8][2]uint64{
	{0x243f6a8885a308d3}, {0x13198a2e03707344}, {0xa4093822299f31d0}, {0x082efa98ec4e6c89},
	{0x452821e638d01377}, {0xbe5466cf34e90c6c}, {0xc0ac29b7c97c50dd}, {0x3f84d5b5b5470917},
}

// blockKey returns the key of the i-th block.
func blockKey(seed archsimd.Uint64x2, i int) archsimd.Uint64x2 {
	return seed.CarrylessMultiplyEven(archsimd.LoadUint64x2Array(&multipliers[i])).Xor(seed)
}

func block(p unsafe.Pointer, off int) archsimd.Uint64x2 {
	return archsimd.LoadUint64x2Array((*[2]uint64)(unsafe.Add(p, off))) //nolint:gosec
}

// clmul multiplies the halves of a block with each other without carries, after
// XORing the i-th key into it.
func clmul(b, seed archsimd.Uint64x2, i int) archsimd.Uint64x2 {
	b = b.Xor(blockKey(seed, i))
	return b.CarrylessMultiplyEvenOdd(b)
}

// StringSIMD hashes the string at q under seed as StringPar does up to 16 bytes.
// Beyond, it takes 16-byte blocks through carry-less multiplications in vector
// registers, independent of each other, and one ordinary multiplication step at
// the end, which a carry-less one cannot replace: it is linear.
//
// It is the candidate built on Go's experimental simd/archsimd package.
func StringSIMD(q unsafe.Pointer, seed uint64) uint64 {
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
	ks := archsimd.BroadcastUint64x2(seed)
	h := clmul(block(p, 0), ks, 0).Xor(clmul(block(p, n-16), ks, 1))
	if n > 32 {
		h = h.Xor(clmul(block(p, 16), ks, 2)).Xor(clmul(block(p, n-32), ks, 3))
	}
	if n > 64 {
		// The first and last 32 bytes are in h. Four lanes take the rest in
		// steps of 64 bytes, multiplying what they hold by a key before they
		// add the next block, so that the position of a block counts.
		h = h.Xor(simdLanes(p, n, ks))
	}
	return fold(hashing.M5^uint64(n), fold(h.GetElem(0)^k1, h.GetElem(1)^k0)) //nolint:gosec
}

// simdLanes hashes the bytes from 32 to at least n-32 of a string of more than
// 64 bytes. The last step overlaps what came before.
func simdLanes(p unsafe.Pointer, n int, ks archsimd.Uint64x2) archsimd.Uint64x2 {
	if n <= 128 {
		return clmul(block(p, 32), ks, 4).Xor(clmul(block(p, 48), ks, 5)).
			Xor(clmul(block(p, n-64), ks, 6)).Xor(clmul(block(p, n-48), ks, 7))
	}
	k := blockKey(ks, 4)
	step := func(l, b archsimd.Uint64x2) archsimd.Uint64x2 {
		return l.CarrylessMultiplyEven(k).Xor(l.CarrylessMultiplyOdd(k)).Xor(b)
	}
	a, b, c, d := block(p, 32).Xor(ks), block(p, 48).Xor(ks), block(p, 64).Xor(ks), block(p, 80).Xor(ks)
	off := 96
	for ; off+64 < n-32; off += 64 {
		a, b = step(a, block(p, off)), step(b, block(p, off+16))
		c, d = step(c, block(p, off+32)), step(d, block(p, off+48))
	}
	off = n - 96
	a, b = step(a, block(p, off)), step(b, block(p, off+16))
	c, d = step(c, block(p, off+32)), step(d, block(p, off+48))
	return clmul(a, ks, 4).Xor(clmul(b, ks, 5)).Xor(clmul(c, ks, 6)).Xor(clmul(d, ks, 7))
}
