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

	"github.com/TomTonic/Set3/lab/inlining/direct32"
	"github.com/TomTonic/Set3/lab/inlining/onecall"
	"github.com/TomTonic/Set3/lab/measure"
	"github.com/TomTonic/rtcompare"
	"github.com/TomTonic/rtcompare/multiproc"
	"github.com/TomTonic/rtcompare/workload"
)

// lookupDirect32 is lookupDirect64 for 32-bit integers.
func lookupDirect32(size int) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		d := makeLookupData(size, uint32Key)
		s := direct32.EmptyWithCapacity[uint32](uint32(size)) //nolint:gosec
		for _, k := range d.members {
			s.Add(k)
		}
		j := 0
		return rtcompare.Candidate{Name: "direct", Batch: func(n uint64) {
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

// direct32Structure and onecallStructure are the builds for the suites that
// modify the set.
func direct32Structure(size int, table []uint32) workload.Structure[*direct32.Set3[uint32]] {
	return workload.Structure[*direct32.Set3[uint32]]{
		Name: "direct",
		New:  func() *direct32.Set3[uint32] { return direct32.EmptyWithCapacity[uint32](uint32(size)) }, //nolint:gosec
		Apply: func(s *direct32.Set3[uint32], run []workload.Op) {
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

func onecallStructure[T comparable](size int, table []T) workload.Structure[*onecall.Set3[T]] {
	return workload.Structure[*onecall.Set3[T]]{
		Name: "onecall",
		New:  func() *onecall.Set3[T] { return onecall.EmptyWithCapacity[T](uint32(size)) }, //nolint:gosec
		Apply: func(s *onecall.Set3[T], run []workload.Op) {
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

// TestRtcompare_HalfWordLookup answers how much faster a set of 32-bit integers
// tells whether it contains a value now that it hashes them inline.
//
// It belongs to phase 2 of the new_hasher plan, which takes the calls out of
// the fixed-size types one after the other. onecall is what the library did for
// these integers before.
//
// For uint32 it compares the library with onecall, and direct with the library
// for what is left to gain. float32 has the same size and so pays for the
// choice of hash without using it. int went from a call to Splitmix64 to the
// inline uint64 hash. A positive delta means the first-named build is faster.
func TestRtcompare_HalfWordLookup(t *testing.T) {
	var pairs []multiproc.Pair
	for _, size := range sizes() {
		n := func(w string) string { return fmt.Sprintf("lookup %s/%d", w, size) }
		pairs = append(pairs,
			measure.Pair(n("uint32 prod vs onecall"), lookupProd(size, uint32Key), lookupOnecall(size, uint32Key)),
			measure.Pair(n("uint32 direct vs prod"), lookupDirect32(size), lookupProd(size, uint32Key)),
			measure.Pair(n("float32 prod vs onecall"), lookupProd(size, float32Key), lookupOnecall(size, float32Key)),
			measure.Pair(n("int prod vs onecall"), lookupProd(size, intKey), lookupOnecall(size, intKey)))
	}
	runCapped(t, multiproc.Pairs(pairs...))
}

// TestRtcompare_HalfWordMutation is the mutating half of
// TestRtcompare_HalfWordLookup: what the inline hash brings to adding and
// removing 32-bit integers.
//
// It belongs to phase 2 of the new_hasher plan and compares the same builds.
//
// For uint32 it compares the library with onecall and direct with the library,
// for int the library with onecall, each in a steady state and for a whole
// build. A positive delta means the first-named build is faster.
func TestRtcompare_HalfWordMutation(t *testing.T) {
	var suites []func(*multiproc.Process) error
	var cfg workload.Config
	opt := workloadOptions(cfg)
	for _, size := range sizes() {
		n := func(w string) string { return fmt.Sprintf("mutate %s/%d", w, size) }
		t32, err := keyTable(size, cfg, uint32Key)
		if err != nil {
			t.Fatal(err)
		}
		ti, err := keyTable(size, cfg, intKey)
		if err != nil {
			t.Fatal(err)
		}
		suites = append(suites,
			workload.Suite(n("uint32 prod vs onecall"), size, prodStructure(size, t32), onecallStructure(size, t32), opt),
			workload.Suite(n("uint32 direct vs prod"), size, direct32Structure(size, t32), prodStructure(size, t32), opt),
			workload.Suite(n("int prod vs onecall"), size, prodStructure(size, ti), onecallStructure(size, ti), opt))
	}
	runCapped(t, multiproc.Suites(suites...))
}
