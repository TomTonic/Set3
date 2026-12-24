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

	"github.com/TomTonic/Set3/lab/inlining/spilled"
	"github.com/TomTonic/Set3/lab/measure"
	"github.com/TomTonic/rtcompare"
	"github.com/TomTonic/rtcompare/multiproc"
	"github.com/TomTonic/rtcompare/workload"
)

// lookupSpilled is the lookup candidate on the copy that takes the address of
// the element itself when hashing it.
func lookupSpilled[T comparable](size int, key func(uint64) T) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		d := makeLookupData(size, key)
		s := spilled.EmptyWithCapacity[T](uint32(size)) //nolint:gosec
		for _, k := range d.members {
			s.Add(k)
		}
		j := 0
		return rtcompare.Candidate{Name: "spilled", Batch: func(n uint64) {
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

// spilledStructure is the same copy for the suites that modify the set.
func spilledStructure[T comparable](size int, table []T) workload.Structure[*spilled.Set3[T]] {
	return workload.Structure[*spilled.Set3[T]]{
		Name: "spilled",
		New:  func() *spilled.Set3[T] { return spilled.EmptyWithCapacity[T](uint32(size)) }, //nolint:gosec
		Apply: func(s *spilled.Set3[T], run []workload.Op) {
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

// floatKey makes keys that are eight bytes wide but still hashed through the
// function value.
func floatKey(id uint64) float64 { return float64(id) * 1.1 }

// TestSpillLookup measures how much faster a set answers "is this in there?"
// because the element stays in a register while it is looked up.
//
// It belongs to the inlining experiment. The spilled variant takes the address
// of the element to hash it, which makes the compiler keep the element on the
// stack for the whole function; the library takes the address of a copy.
//
// It compares the two for integers, strings and floats, and the library with
// direct64 for what is left to gain on integers. It reports and asserts nothing
// about speed.
func TestSpillLookup(t *testing.T) {
	var pairs []multiproc.Pair
	for _, size := range sizes() {
		n := func(w string) string { return fmt.Sprintf("lookup %s/%d", w, size) }
		pairs = append(pairs,
			measure.Pair(n("uint64 prod vs spilled"), lookupProd(size, uint64Key), lookupSpilled(size, uint64Key)),
			measure.Pair(n("uint64 direct vs prod"), lookupDirect64(size), lookupProd(size, uint64Key)),
			measure.Pair(n("string prod vs spilled"), lookupProd(size, stringKey), lookupSpilled(size, stringKey)),
			measure.Pair(n("float64 prod vs spilled"), lookupProd(size, floatKey), lookupSpilled(size, floatKey)))
	}
	runCapped(t, multiproc.Pairs(pairs...))
}

// TestSpillMutation measures the same for a set that is being filled or whose
// elements keep changing.
//
// It belongs to the inlining experiment and complements TestSpillLookup for
// Add, Remove and the rehash, which hash their elements in the same way.
//
// It compares the library with the spilled variant for integers and strings,
// and with direct64 for integers, in a steady state and while building. It
// reports and asserts nothing about speed.
func TestSpillMutation(t *testing.T) {
	var suites []func(*multiproc.Process) error
	var cfg workload.Config
	for _, size := range sizes() {
		n := func(w string) string { return fmt.Sprintf("mutate %s/%d", w, size) }
		opt := workloadOptions(cfg)
		tu, err := keyTable(size, cfg, uint64Key)
		if err != nil {
			t.Fatal(err)
		}
		ts, err := keyTable(size, cfg, stringKey)
		if err != nil {
			t.Fatal(err)
		}
		suites = append(suites,
			workload.Suite(n("uint64 prod vs spilled"), size, prodStructure(size, tu), spilledStructure(size, tu), opt),
			workload.Suite(n("uint64 direct vs prod"), size, direct64Structure(size, tu), prodStructure(size, tu), opt),
			workload.Suite(n("string prod vs spilled"), size, prodStructure(size, ts), spilledStructure(size, ts), opt))
	}
	runCapped(t, multiproc.Suites(suites...))
}
