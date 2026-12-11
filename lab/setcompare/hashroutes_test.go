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

	"github.com/TomTonic/Set3/hashing"
	"github.com/TomTonic/Set3/lab/measure"
	"github.com/TomTonic/rtcompare"
)

var hashSink uint64

// HashSinkValue exists for the same reason as SinkValue: to be read.
func HashSinkValue() uint64 { return hashSink }

// TestStringHashRoutes measures what Set3 pays to hash a string against what
// Go's own runtime pays for the same string.
//
// It exists to settle a question the suite raises but cannot answer. Set3 loses
// the string lookup workloads, and the obvious explanation is the hash: the Go
// runtime hashes strings with AES instructions on amd64 and arm64, and Set3 uses
// a portable wyhash-derived routine that has no such shortcut. This comparison
// checks that explanation instead of assuming it. When it was still a Go
// benchmark — AMD Ryzen 9 7900, Go 1.26.8, 20-byte keys — it put the two
// routines at 3.83 ns and 3.48 ns, a third of a nanosecond, which accounts for
// the gap at a thousand elements (0.47 ns) and comes nowhere near the gap at a
// quarter of a million (12.6 ns). Those figures predate rtcompare across
// processes; rerun this before quoting them again.
//
// What is left as the candidate explanation is the load factor. Set3 fills to
// 83% where the native map runs near 47%, which is the whole of Set3's memory
// advantage and is bought with longer probe sequences. With a string key every
// candidate slot in a probe costs a pointer dereference into scattered string
// data, so a longer chain costs cache misses rather than instructions — which
// is invisible in L1 and expensive out of it. That is a hypothesis this
// comparison does not test; it is recorded here so that the next person does
// not re-derive the part that has already been ruled out.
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
