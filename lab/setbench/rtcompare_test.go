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

package setbench

import (
	"fmt"
	"math/bits"
	"os"
	"reflect"
	"strconv"
	"testing"

	set3 "github.com/TomTonic/Set3"

	"github.com/TomTonic/Set3/internal/hashing"
	"github.com/TomTonic/Set3/lab/measure"
	"github.com/TomTonic/rtcompare"
	"github.com/TomTonic/rtcompare/multiproc"
	"github.com/TomTonic/rtcompare/workload"
)

// Set3 against map[T]struct{} over five key types, chosen by the route each
// takes through package hashing: a plain integer, a string, a struct hashed as
// one raw block, and two structs the generator has to take apart — one for a
// float field, one for a string field. lab/setcompare is the broad survey;
// this is the narrow one, and the only place the float struct is measured
// inside a set.

var rtcompareSetSink uint64

type rtEligibleStructKey struct {
	A uint64
	B uint64
	C uint64
}

type rtNonEligibleFloatStructKey struct {
	A uint64
	F float64
}

type rtNonEligibleStringStructKey struct {
	A uint64
	S string
}

// The key makers are injective: distinct inputs give distinct keys, so a
// stream of distinct uint64 keys stays a stream of distinct elements.

func uint64Key(k uint64) uint64 { return k }

func stringKey(k uint64) string { return "k:" + strconv.FormatUint(k, 16) }

func eligibleStructKey(k uint64) rtEligibleStructKey {
	return rtEligibleStructKey{A: k, B: k ^ 0x9e3779b97f4a7c15, C: bits.RotateLeft64(k, 17)}
}

func floatStructKey(k uint64) rtNonEligibleFloatStructKey {
	return rtNonEligibleFloatStructKey{A: k, F: float64(k>>11) * 0x1p-53}
}

func stringStructKey(k uint64) rtNonEligibleStringStructKey {
	return rtNonEligibleStringStructKey{A: k, S: "s:" + strconv.FormatUint(k>>40, 16)}
}

// rtSetSize is the number of elements at rest. SET3_RTCOMPARE_SIZE overrides
// it; under -short it is small, because the smoke run measures nothing.
func rtSetSize(t *testing.T) int {
	t.Helper()
	if testing.Short() {
		return 1024
	}
	raw := os.Getenv("SET3_RTCOMPARE_SIZE")
	if raw == "" {
		return 16_384
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < 64 {
		t.Fatalf("SET3_RTCOMPARE_SIZE=%q: want an integer of at least 64", raw)
	}
	return n
}

// lookupData returns size distinct members and a query stream that alternates
// a member with a key that is not one, from a fixed seed.
func lookupData[T comparable](size int, key func(uint64) T) (members, queries []T) {
	rng := rtcompare.NewDPRNG(0x5e7_3_0001)
	seen := make(map[uint64]bool, 2*size)
	draw := func() uint64 {
		for {
			if x := rng.Uint64(); !seen[x] {
				seen[x] = true
				return x
			}
		}
	}
	members = make([]T, size)
	for i := range members {
		members[i] = key(draw())
	}
	queries = make([]T, 0, 2*size)
	for i := range size {
		queries = append(queries, members[(i*13+7)%size], key(draw()))
	}
	return members, queries
}

// lookupPair compares Contains on a populated Set3 with a lookup in a
// populated map, half hits and half misses. Each side builds its own copy of
// the data in its builder, so that multiproc's alternating build order applies.
func lookupPair[T comparable](name string, size int, key func(uint64) T) multiproc.Pair {
	return measure.Pair(name+" Set3 vs map",
		func() rtcompare.Candidate {
			members, queries := lookupData(size, key)
			s := set3.EmptyWithCapacity[T](uint32(size)) //nolint:gosec
			for _, k := range members {
				s.Add(k)
			}
			j := 0
			return rtcompare.Candidate{Name: "Set3", Batch: func(n uint64) {
				var hits uint64
				for range n {
					if s.Contains(queries[j]) {
						hits++
					}
					if j++; j == len(queries) {
						j = 0
					}
				}
				rtcompareSetSink += hits
			}}
		},
		func() rtcompare.Candidate {
			members, queries := lookupData(size, key)
			m := make(map[T]struct{}, size)
			for _, k := range members {
				m[k] = struct{}{}
			}
			j := 0
			return rtcompare.Candidate{Name: "map", Batch: func(n uint64) {
				var hits uint64
				for range n {
					if _, ok := m[queries[j]]; ok {
						hits++
					}
					if j++; j == len(queries) {
						j = 0
					}
				}
				rtcompareSetSink += hits
			}}
		})
}

func assertRawEligibilityExpectation[T comparable](t *testing.T, expected bool) {
	t.Helper()
	var zero T
	typeInfo := hashing.CanUseUnsafeRawByteBlockHasherType(reflect.TypeOf(zero))
	if typeInfo.Eligible != expected {
		t.Fatalf("raw-byte eligibility mismatch for %T: got %v want %v (reason: %s)", zero, typeInfo.Eligible, expected, typeInfo.Reason)
	}
}

func assertKeyRoutes(t *testing.T) {
	t.Helper()
	assertRawEligibilityExpectation[rtEligibleStructKey](t, true)
	assertRawEligibilityExpectation[rtNonEligibleFloatStructKey](t, false)
	assertRawEligibilityExpectation[rtNonEligibleStringStructKey](t, false)
}

// TestRtcompare_Set3_vs_NativeMap answers how fast a membership test on a
// Set3 is against the same test on a map[T]struct{}, for each of the routes a
// key can take through the hashing package.
//
// It belongs to the older setbench survey, now measured with rtcompare across
// processes through lab/measure; lab/setcompare covers the same question for
// more workloads and sizes.
//
// Both containers hold the same SET3_RTCOMPARE_SIZE elements (16384 by
// default) and answer the same stream of half hits and half misses; a positive
// delta means Set3 is faster.
func TestRtcompare_Set3_vs_NativeMap(t *testing.T) {
	assertKeyRoutes(t)
	size := rtSetSize(t)
	measure.Run(t,
		lookupPair("uint64", size, uint64Key),
		lookupPair("string", size, stringKey),
		lookupPair("raw-block struct", size, eligibleStructKey),
		lookupPair("float struct", size, floatStructKey),
		lookupPair("string struct", size, stringStructKey),
	)
}

// keyTable maps every element ID the workload streams for target can use to
// its key of type T, so that the replay reads a key instead of computing one —
// a string key would otherwise allocate inside the measured region. Both
// structures read the same table, so the read costs them alike.
func keyTable[T any](target int, cfg workload.Config, key func(uint64) T) ([]T, error) {
	build, err := workload.Build(target, cfg)
	if err != nil {
		return nil, fmt.Errorf("build stream: %w", err)
	}
	cycle, err := workload.Cycle(target, cfg)
	if err != nil {
		return nil, fmt.Errorf("cycle stream: %w", err)
	}
	var maxID uint32
	for _, ops := range [][]workload.Op{build, cycle} {
		for _, op := range ops {
			maxID = max(maxID, op.ID)
		}
	}
	table := make([]T, maxID+1)
	for id := range table {
		table[id] = key(cfg.Key(uint32(id))) //nolint:gosec
	}
	return table, nil
}

// insertDeleteSuite compares the two structures under rtcompare's workload
// streams: a steady state of insertions and deletions around size elements,
// and a build from empty with a realistic history.
func insertDeleteSuite[T comparable](t *testing.T, name string, size int, key func(uint64) T) func(*multiproc.Process) error {
	t.Helper()
	var cfg workload.Config
	table, err := keyTable(size, cfg, key)
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	set := workload.Structure[*set3.Set3[T]]{
		Name: "Set3",
		New:  func() *set3.Set3[T] { return set3.EmptyWithCapacity[T](uint32(size)) }, //nolint:gosec
		Apply: func(s *set3.Set3[T], run []workload.Op) {
			for _, op := range run {
				if op.Kind == workload.Insert {
					s.Add(table[op.ID])
				} else {
					s.Remove(table[op.ID])
				}
			}
		},
	}
	native := workload.Structure[map[T]struct{}]{
		Name: "map",
		New:  func() map[T]struct{} { return make(map[T]struct{}, size) },
		Apply: func(m map[T]struct{}, run []workload.Op) {
			for _, op := range run {
				if op.Kind == workload.Insert {
					m[table[op.ID]] = struct{}{}
				} else {
					delete(m, table[op.ID])
				}
			}
		},
	}
	opt := workload.Options{Config: cfg, SteadyState: measure.Options()}
	if testing.Short() {
		opt.Build = measure.Options()
	}
	return workload.Suite(name+" Set3 vs map", size, set, native, opt)
}

// TestRtcompare_Set3_vs_NativeMap_InsertDelete answers how fast a Set3 absorbs
// insertions and deletions against a map[T]struct{}, both once it holds its
// working set and while it is being built up to it.
//
// It is the mutating half of TestRtcompare_Set3_vs_NativeMap, measured with
// rtcompare's workload package across processes through lab/measure. The
// workload streams end where they began and never delete what they did not
// insert, which a hand-written insert-then-delete loop gets wrong.
//
// For each key type it reports a steady-state comparison per operation and a
// build comparison per whole build; a positive delta means Set3 is faster.
func TestRtcompare_Set3_vs_NativeMap_InsertDelete(t *testing.T) {
	assertKeyRoutes(t)
	size := rtSetSize(t)
	measure.RunSuite(t, multiproc.Suites(
		insertDeleteSuite(t, "uint64", size, uint64Key),
		insertDeleteSuite(t, "string", size, stringKey),
		insertDeleteSuite(t, "raw-block struct", size, eligibleStructKey),
		insertDeleteSuite(t, "float struct", size, floatStructKey),
		insertDeleteSuite(t, "string struct", size, stringStructKey),
	))
}
