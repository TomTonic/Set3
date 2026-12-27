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
	"testing"

	set3 "github.com/TomTonic/Set3"
	"github.com/TomTonic/Set3/internal/hashing"
	"github.com/TomTonic/Set3/lab/inlining/onecall"
	"github.com/TomTonic/Set3/lab/measure"
	"github.com/TomTonic/rtcompare"
	"github.com/TomTonic/rtcompare/multiproc"
	"github.com/TomTonic/rtcompare/workload"
)

// words2 is as wide as a string, so that a set of it asks whether it holds
// strings; words4 is the widest block with a hash routine of its own.
type (
	words2 struct{ a, b uint64 }
	words4 struct{ a, b, c, d uint64 }
)

func words2Key(id uint64) words2 { return words2{mix(id), id} }

func words4Key(id uint64) words4 { return words4{mix(id), id, mix(id + 1), id + 2} }

// chainedProd and chainedOnecall are chainedLookup for the library as it is and
// for package onecall.
func chainedProd(size int, key func(uint64) string) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		d := makeLookupData(size, key)
		q := chainedQueries(d)
		s := set3.EmptyWithCapacity[string](uint32(size)) //nolint:gosec
		for _, k := range d.members {
			s.Add(k)
		}
		j := 0
		return rtcompare.Candidate{Name: "prod", Batch: func(n uint64) {
			var hits uint64
			for range n {
				step := 1
				if s.Contains(q[j]) {
					step = 2
				}
				hits += uint64(step) //nolint:gosec
				j = (j + step) & (len(q) - 1)
			}
			sink += hits
		}}
	}
}

func chainedOnecall(size int, key func(uint64) string) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		d := makeLookupData(size, key)
		q := chainedQueries(d)
		s := onecall.EmptyWithCapacity[string](uint32(size)) //nolint:gosec
		for _, k := range d.members {
			s.Add(k)
		}
		j := 0
		return rtcompare.Candidate{Name: "onecall", Batch: func(n uint64) {
			var hits uint64
			for range n {
				step := 1
				if s.Contains(q[j]) {
					step = 2
				}
				hits += uint64(step) //nolint:gosec
				j = (j + step) & (len(q) - 1)
			}
			sink += hits
		}}
	}
}

// blockPair compares the library's hash of a plain struct, reached directly,
// with the same hash reached through HashAsByteArray as it used to be.
func blockPair[T comparable](name string, size int, key func(uint64) T) multiproc.Pair {
	return measure.Pair(fmt.Sprintf("lookup %s direct vs dispatched/%d", name, size),
		lookupWithHash("direct", size, key, hashing.MakeRuntimeHasher[T](1).Func()),
		lookupWithHash("dispatched", size, key, hashing.HashAsByteArray[T]))
}

// TestRtcompare_StringAdopted answers whether the library got faster when it
// began to hash strings of more than 128 bytes with hash/maphash and to reach
// the hash of plain structs without a detour, and what that costs others.
//
// It concludes phase 3 of the new_hasher plan and follows
// TestRtcompare_LongStrings and TestRtcompare_StringFork. prod is the library.
// onecall is the same code without any choice before the call of the hash, so
// for strings it is the library from before the change.
//
// It compares, a positive delta meaning the first-named is faster:
//   - prod with onecall looking up strings of single and of mixed lengths at
//     three sizes, in chained lookups, and adding and removing them;
//   - prod with onecall for a struct as wide as a string, which only pays for
//     the question whether it is one;
//   - for structs of two to four uint64, the hash reached directly with the
//     same hash reached through HashAsByteArray.
func TestRtcompare_StringAdopted(t *testing.T) {
	var pairs []multiproc.Pair
	type kind struct {
		name string
		key  func(uint64) string
	}
	len8, short, long := kind{"len 8", stringOfLength(8)}, kind{"mixed 8-40", mixedString}, kind{"mixed 8-256", longMixedString}
	lookup := func(size int, kinds ...kind) {
		for _, k := range kinds {
			pairs = append(pairs, measure.Pair(fmt.Sprintf("lookup %s prod vs onecall/%d", k.name, size),
				lookupProd(size, k.key), lookupOnecall(size, k.key)))
		}
	}
	const small, medium, large = 1024, 16_384, 262_144
	lookup(small, len8, kind{"len 20", stringOfLength(20)}, kind{"len 100", stringOfLength(100)},
		kind{"len 192", stringOfLength(192)}, kind{"len 256", stringOfLength(256)}, short, long)
	lookup(medium, len8, short, long)
	if !testing.Short() {
		lookup(large, len8, short, long)
	}
	for _, k := range []kind{len8, long} {
		pairs = append(pairs, measure.Pair(fmt.Sprintf("chained %s prod vs onecall/%d", k.name, small),
			chainedProd(small, k.key), chainedOnecall(small, k.key)))
	}
	pairs = append(pairs,
		measure.Pair(fmt.Sprintf("lookup 2 uint64 prod vs onecall/%d", small),
			lookupProd(small, words2Key), lookupOnecall(small, words2Key)),
		blockPair("2 uint64", small, words2Key), blockPair("3 uint64", small, words3Key),
		blockPair("4 uint64", small, words4Key), blockPair("3 uint64", medium, words3Key))

	suites := []func(*multiproc.Process) error{multiproc.Pairs(pairs...)}
	var cfg workload.Config
	for _, size := range []int{small, medium} {
		for _, k := range []kind{short, long} {
			table, err := idTable(size, cfg, k.key)
			if err != nil {
				t.Fatal(err)
			}
			suites = append(suites, workload.Suite(fmt.Sprintf("mutate %s prod vs onecall/%d", k.name, size), size,
				prodStructure(size, table), onecallStructure(size, table), workloadOptions(cfg)))
		}
	}
	runCapped(t, multiproc.Suites(suites...))
}
