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

// Package direct64 is Set3 with its uint64 hash called directly instead of
// through a function value, so that the compiler can inline it into Contains,
// Add, Remove and the rehash.
//
// It exists to measure how much that inlining is worth, which is the question
// the new_hasher branch was started on. set3.go and compact.go are copied here
// unchanged except for the hash call; the copies are generated and kept current
// by lab/inlining's TestGeneratedCopiesAreCurrent.
//
// Only eight-byte integer elements are hashed correctly: labHash reads every
// element as a uint64. A choice by type inside labHash would have been more
// general, but the compiler counts the branches it later removes against the
// inlining budget, and a switch over unsafe.Sizeof put labHash at 259 against a
// budget of 80. One package per type is what an upper bound needs.
package direct64

import (
	"math/bits"
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
)

// labHash is hashing.HashI64WHdet written out down to the multiplications, so
// that it stays inside the inlining budget wherever it is compiled.
// TestDirect64HashIsTheProductionHash holds the two equal.
func labHash[T comparable](seed uint64, _ hashing.HashFunction, k T) uint64 {
	a := *(*uint64)(unsafe.Pointer(&k)) //nolint:gosec
	hi, lo := bits.Mul64(a^hashing.P1, bits.RotateLeft64(a, 32)^seed)
	hi, lo = bits.Mul64(hashing.M5^8, hi^lo)
	return hi ^ lo
}
