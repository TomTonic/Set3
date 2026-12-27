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

package setcompare

import (
	"hash/maphash"
	"testing"
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
	"github.com/TomTonic/Set3/lab/measure"
	"github.com/TomTonic/rtcompare"
)

var hashSink uint64

// HashSinkValue exists for the same reason as SinkValue: to be read.
func HashSinkValue() uint64 { return hashSink }

// TestStringHashRoutes measures what Set3 pays to hash a string against what
// Go's own runtime pays for the same string.
//
// It exists to settle a question the suite raises but cannot answer: how much
// of a string lookup's cost is the hash. The Go runtime hashes strings with AES
// instructions on amd64 and arm64, and Set3 uses a portable wyhash-derived
// routine that has no such shortcut, so the hash is the obvious suspect
// whenever string keys are Set3's weakest column. This comparison checks that
// instead of assuming it.
//
// On an M1 Pro, Go 1.27.5, 20-byte keys, pooled over six processes, it put
// Set3's routine at 3.14 ns against the runtime's 4.54 ns: 30.6% faster
// [29.3%, 31.9%]. In that run the suite had no string cell losing to the native
// map. When this was still a Go benchmark on an x86 machine, at a load factor
// of 6.667, it put the two at 3.83 ns and 3.48 ns while Set3 lost several
// string workloads; that the gap was far smaller than the losses at large
// sizes pointed at the occupancy rather than the hash, and the default was
// retuned to 4.8 since.
//
// Both routines hash the same 4096 member keys in the same order; a positive
// delta means Set3's routine is faster.
func TestStringHashRoutes(t *testing.T) {
	const mask = 4095
	set3Route := func() rtcompare.Candidate {
		keys := buildKeys(makeStringKey, memberDomain, mask+1)
		seed := uint64(0x243f6a8885a308d3)
		return rtcompare.Candidate{Name: "hashing.HashString", Batch: func(n uint64) {
			var acc uint64
			for i := range n {
				s := keys[i&mask]
				acc += hashing.HashString(unsafe.Pointer(&s), seed)
			}
			hashSink += acc
		}}
	}
	runtimeRoute := func() rtcompare.Candidate {
		keys := buildKeys(makeStringKey, memberDomain, mask+1)
		seed := maphash.MakeSeed()
		return rtcompare.Candidate{Name: "maphash.String", Batch: func(n uint64) {
			var acc uint64
			for i := range n {
				acc += maphash.String(seed, keys[i&mask])
			}
			hashSink += acc
		}}
	}
	measure.Run(t, measure.Pair("string Set3 HashString vs runtime maphash.String", set3Route, runtimeRoute))
}
