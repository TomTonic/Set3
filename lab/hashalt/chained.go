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
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
)

// The former hashes of fixed-size blocks and of structs of floats, which went
// with StringChained: sixteen-byte rounds in a chain. Each has the shape the
// library's had, and has now, so that a comparison shows the arithmetic only.

// Chained24 is what hashing used for 24-byte blocks, three uint64 for example.
func Chained24(p unsafe.Pointer, seed uint64) uint64 {
	k1 := seed ^ hashing.P1
	h := fold(load8(p, 0)^k1, load8(p, 8)^seed^hashing.P0)
	return fold(hashing.M5^24, fold(load8(p, 8)^k1, load8(p, 16)^h))
}

func chainedFixedSize(size int) hashing.HashFunction {
	switch size {
	case 24:
		return Chained24
	default:
		return nil
	}
}

// ChainedAsByteArray is hashing.HashAsByteArray, through which the library
// hashes structs and arrays that are one block of memory, with the former
// arithmetic. It has the same calls: the function for the size, if there is one,
// is looked up and called through a pointer.
func ChainedAsByteArray[K comparable](p unsafe.Pointer, seed uint64) uint64 {
	size := int(unsafe.Sizeof(*(*K)(p))) //nolint:gosec
	if specialized := chainedFixedSize(size); specialized != nil {
		return specialized(p, seed)
	}
	return chainedBlock(p, size, seed)
}

// canonicalWord is hashing.wordAt8: the word at p+off, equal for equal floats
// if the low bit of canon is set.
func canonicalWord(p unsafe.Pointer, off uintptr, canon uint16) uint64 {
	u := *(*uint64)(unsafe.Add(p, off)) //nolint:gosec
	if canon&1 != 0 {
		switch a := u << 1; {
		case a == 0:
			return 0
		case a > 0xffe0000000000000: // +Inf << 1
			return 0x7ff8000000000000
		}
	}
	return u
}

// ChainedWords6 returns what hashing used for six eight-byte words at the
// offsets o, those with their bit in canon set being float64.
func ChainedWords6(o [6]uintptr, canon uint16) hashing.HashFunction {
	o0, o1, o2, o3, o4, o5 := o[0], o[1], o[2], o[3], o[4], o[5]
	return func(p unsafe.Pointer, seed uint64) uint64 {
		w0, w1, w2 := canonicalWord(p, o0, canon), canonicalWord(p, o1, canon>>1), canonicalWord(p, o2, canon>>2)
		w3, w4, w5 := canonicalWord(p, o3, canon>>3), canonicalWord(p, o4, canon>>4), canonicalWord(p, o5, canon>>5)
		k1 := seed ^ hashing.P1
		h := fold(w0^k1, w1^seed^hashing.P0)
		h = fold(w2^k1, w3^h)
		return fold(hashing.M5^48, fold(w4^k1, w5^h))
	}
}
