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

// Package direct32 is direct64 for 32-bit integers: Set3 with its uint32 hash
// called directly and without the choice of hash the library makes first, the
// upper bound for what inlining that hash can gain. See direct64 for why there
// is one package per type.
//
// Only four-byte integer elements are hashed correctly: labHash reads every
// element as a uint32.
package direct32

import (
	"math/bits"
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
)

// labHash is hashing.HashI32WHdet written out down to the multiplications, so
// that it stays inside the inlining budget wherever it is compiled.
// TestDirect32HashIsTheProductionHash holds the two equal.
func labHash[T comparable](seed uint64, _ hashing.HashFunction, k T) uint64 {
	a := hashing.GoldenRatio32 * uint64(*(*uint32)(unsafe.Pointer(&k))) //nolint:gosec
	hi, lo := bits.Mul64(a^hashing.P1, a^seed)
	hi, lo = bits.Mul64(hashing.M5^4, hi^lo)
	return hi ^ lo
}
