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

// Package forkstr is Set3 that hashes long strings with hash/maphash and
// decides so itself, before it calls the string hash through its function value.
//
// A hash that may call another one needs a stack frame for every string it
// hashes; the set's methods have one anyway. set3.go and compact.go are copied
// here unchanged except for the hash call; the copies are generated and kept
// current by lab/inlining's TestGeneratedCopiesAreCurrent.
//
// Only sets of strings work: the methods read every element as a string.
package forkstr

import (
	"hash/maphash"
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
)

// longerThan is the length above which a string goes to hash/maphash. In
// TestRtcompare_LongStrings the two hashes were equally fast at 128 bytes in
// lookups that wait for each other.
const longerThan = 128

// hashLong hashes the string at p with hash/maphash.
//
// It stays a call of its own so that the set's methods grow by no more than
// the question for the length.
//
//go:noinline
func hashLong(p unsafe.Pointer, seed uint64) uint64 {
	return maphash.Comparable(hashing.SeedToMaphashSeed(seed), *(*string)(p))
}
