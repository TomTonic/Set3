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

package inlining

import (
	"fmt"
	"os"
	"testing"
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
	"github.com/TomTonic/Set3/lab/hashalt"
	"github.com/TomTonic/Set3/lab/inlining/forkstr"
	"github.com/TomTonic/Set3/lab/measure"
	"github.com/TomTonic/rtcompare"
	"github.com/TomTonic/rtcompare/multiproc"
)

// lookupForkedOutside is lookupWithHash for package forkstr, which decides
// between the two string hashes in the set.
func lookupForkedOutside(size int, key func(uint64) string) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		d := makeLookupData(size, key)
		s := forkstr.EmptyWithCapacity[string](uint32(size)) //nolint:gosec
		for _, k := range d.members {
			s.Add(k)
		}
		j := 0
		return rtcompare.Candidate{Name: "outside", Batch: func(n uint64) {
			var hits uint64
			for range n {
				if s.Contains(d.queries[j]) {
					hits++
				}
				if j++; j == len(d.queries) {
					j = 0
				}
			}
			sink += hits
		}}
	}
}

// hashOf hashes a string with fn under a fixed seed.
func hashOf(fn hashing.HashFunction, s string) uint64 { return fn(unsafe.Pointer(&s), 1) }

// TestForkedStringHashesFindTheirStrings makes sure that a set hashing long
// strings another way than short ones still finds exactly what was added.
//
// It belongs to TestRtcompare_StringFork, whose variants it covers.
//
// It adds strings of 8 to 256 bytes to a set of package forkstr, and requires
// each to be found and others not to be. The hashes of package hashalt have to
// equal the library's up to 48 bytes.
func TestForkedStringHashesFindTheirStrings(t *testing.T) {
	s := forkstr.Empty[string]()
	for id := range uint64(2000) {
		s.Add(longMixedString(id))
	}
	for id := range uint64(4000) {
		if got := s.Contains(longMixedString(id)); got != (id < 2000) {
			t.Fatalf("string %d found: %v", id, got)
		}
	}
	for n := 8; n <= 48; n++ {
		k := stringOfLength(n)(uint64(n)) //nolint:gosec
		want := hashOf(hashing.HashString, k)
		if hashOf(hashalt.StringForkLast, k) != want || hashOf(hashalt.StringForkNosplit, k) != want {
			t.Errorf("%d bytes: a forked hash differs from the library's", n)
		}
	}
}

// TestRtcompare_StringFork answers what makes short strings slower when their
// hash may hand long ones to hash/maphash, and whether the set can avoid it by
// deciding itself.
//
// It belongs to phase 3 of the new_hasher plan and follows
// TestRtcompare_LongStrings, where that cost 6 to 7 % of a lookup.
//
// In sets of 1024 strings of 8 and of 20 bytes it compares with par, the
// library's hash: "first", StringMaphash; "last", the same with the question for
// the length in par's order; "nosplit", that without the stack check; and
// "outside", package forkstr. At 256 bytes it compares outside with par. "copy"
// is par compared with the library's own compilation of the same code, which
// shows how much mere placement in memory changes. A positive delta means the
// first-named is faster. SET3_SKIP_VALIDATION=1 leaves out rtcompare's check
// of its own noise, for a first look.
func TestRtcompare_StringFork(t *testing.T) {
	const size = 1024
	var pairs []multiproc.Pair
	add := func(length int, name string, a func() rtcompare.Candidate) {
		pair := measure.Pair(fmt.Sprintf("lookup len %d %s vs par/%d", length, name, size), a,
			lookupWithHash("par", size, stringOfLength(length), hashing.HashString))
		if os.Getenv("SET3_SKIP_VALIDATION") == "1" {
			pair.Options.SkipValidation = true
		}
		pairs = append(pairs, pair)
	}
	for _, n := range []int{8, 20} {
		key := stringOfLength(n)
		add(n, "copy", lookupWithHash("copy", size, key, hashalt.StringPar))
		add(n, "first", lookupWithHash("first", size, key, hashalt.StringMaphash))
		add(n, "last", lookupWithHash("last", size, key, hashalt.StringForkLast))
		add(n, "nosplit", lookupWithHash("nosplit", size, key, hashalt.StringForkNosplit))
		add(n, "outside", lookupForkedOutside(size, key))
	}
	add(256, "outside", lookupForkedOutside(size, stringOfLength(256)))
	runCapped(t, multiproc.Pairs(pairs...))
}
