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
	"github.com/TomTonic/Set3/lab/hashalt"
	"github.com/TomTonic/Set3/lab/measure"
	"github.com/TomTonic/rtcompare"
	"github.com/TomTonic/rtcompare/multiproc"
	"github.com/TomTonic/rtcompare/workload"
)

// hashStructure is prodStructure for a set that hashes with fn.
func hashStructure(name string, size int, table []string, fn hashing.HashFunction) workload.Structure[*set3.Set3[string]] {
	return workload.Structure[*set3.Set3[string]]{
		Name: name,
		New: func() *set3.Set3[string] {
			return set3.EmptyWithCapacityAndHashFunction[string](uint32(size), fn) //nolint:gosec
		},
		Apply: func(s *set3.Set3[string], run []workload.Op) {
			for _, op := range run {
				if op.Kind == workload.Insert {
					s.Add(table[op.ID])
				} else {
					s.Remove(table[op.ID])
				}
			}
		},
	}
}

// chainedQueries are 4096 queries, members and non-members in an order no
// branch predictor can learn: whether a query hits depends on mix of its index.
func chainedQueries(d lookupData[string]) []string {
	q := make([]string, 4096)
	for i := range q {
		if mix(uint64(i)+1<<40)&1 == 0 { //nolint:gosec
			q[i] = d.members[(i*13+7)%len(d.members)]
		} else {
			q[i] = d.queries[2*(i%len(d.members))+1]
		}
	}
	return q
}

// chainedLookup is lookupWithHash with each query chosen by the answer to the
// one before: the next index moves by one on a miss and by two on a hit. The
// processor cannot start the next hash before the last lookup is decided,
// unless it guesses, and it cannot guess the unpredictable hits right.
func chainedLookup(name string, size int, key func(uint64) string, fn hashing.HashFunction) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		d := makeLookupData(size, key)
		q := chainedQueries(d)
		s := set3.EmptyWithCapacityAndHashFunction[string](uint32(size), fn) //nolint:gosec
		for _, k := range d.members {
			s.Add(k)
		}
		j := 0
		return rtcompare.Candidate{Name: name, Batch: func(n uint64) {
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

// TestRtcompare_StringConfirm decided that StringPar replaces StringChained as
// the string hash of the library: whether looking strings up in a set, and
// adding and removing them, gets faster in large sets too.
//
// It belongs to phase 3 of the new_hasher plan and follows
// TestRtcompare_StringCandidates, where par beat that hash ("now") by
// 7 to 25 % in a set of 1024. Go 1.28 hashes short map keys with wyhash
// instead of AES because, as its authors found, AES only pays off when lookups
// do not wait on each other; the chained lookups test that against Go's hash in
// our set.
//
// It compares, a positive delta meaning the first-named is faster:
//   - par with now looking up strings of 20 and 40 bytes and of mixed lengths
//     (8 to 40) in sets of 16 384 and 262 144;
//   - par with now adding and removing strings of mixed lengths at three
//     sizes, in a steady state and for a whole build;
//   - par with Go's map hash in chained lookups of strings of 8, 40, 100 and
//     192 bytes in a set of 1024.
func TestRtcompare_StringConfirm(t *testing.T) {
	var pairs []multiproc.Pair
	for _, size := range []int{16_384, 262_144} {
		for _, k := range []struct {
			name string
			key  func(uint64) string
		}{{"len 20", stringOfLength(20)}, {"len 40", stringOfLength(40)}, {"mixed", mixedString}} {
			pairs = append(pairs, measure.Pair(fmt.Sprintf("lookup %s par vs now/%d", k.name, size),
				lookupWithHash("par", size, k.key, hashalt.StringPar),
				lookupWithHash("now", size, k.key, hashalt.StringChained)))
		}
	}
	const chainSize = 1024
	for _, n := range []int{8, 40, 100, 192} {
		pairs = append(pairs, measure.Pair(fmt.Sprintf("chained len %d par vs runtime/%d", n, chainSize),
			chainedLookup("par", chainSize, stringOfLength(n), hashalt.StringPar),
			chainedLookup("runtime", chainSize, stringOfLength(n), RuntimeHasher[string]())))
	}
	suites := []func(*multiproc.Process) error{multiproc.Pairs(pairs...)}
	var cfg workload.Config
	opt := workloadOptions(cfg)
	for _, size := range sizes() {
		table, err := idTable(size, cfg, mixedString)
		if err != nil {
			t.Fatal(err)
		}
		suites = append(suites, workload.Suite(fmt.Sprintf("mutate mixed par vs now/%d", size), size,
			hashStructure("par", size, table, hashalt.StringPar),
			hashStructure("now", size, table, hashalt.StringChained), opt))
	}
	runCapped(t, multiproc.Suites(suites...))
}
