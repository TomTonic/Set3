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
	"github.com/TomTonic/Set3/lab/inlining/direct64"
	"github.com/TomTonic/Set3/lab/inlining/directstr"
	"github.com/TomTonic/Set3/lab/inlining/onecall"
	"github.com/TomTonic/Set3/lab/inlining/threecall"
	"github.com/TomTonic/Set3/lab/measure"
	"github.com/TomTonic/rtcompare"
	"github.com/TomTonic/rtcompare/multiproc"
	"github.com/TomTonic/rtcompare/workload"
)

// The builds, by the name each comparison uses:
//
//	prod       the library: no call for a 64- or 32-bit integer or float or a pointer, one indirect
//	           call else
//	threecall  the library as users ran it before: call Hash, call Noescape,
//	           indirect call, for every type
//	onecall    one indirect call for every type
//	direct     uint64, uint32: no call and no choice; string: one static call to HashString
//	runtime    the library with the map's hasher: one indirect call
//
// prod vs threecall is what the change brought users, prod vs onecall what the
// inline hash adds to dropping the wrapper, and direct vs prod what the choice
// of hash still costs.

var sink uint64

// sizes are the set sizes measured: in L1, in L2, and past most caches.
func sizes() []int {
	if testing.Short() {
		return []int{1024}
	}
	return []int{1024, 16_384, 262_144}
}

// The lookup builders. Each fills its own set from the shared data, so that
// multiproc's alternating build order applies, and walks a query stream of
// half members and half non-members. They are spelled out per build rather
// than shared through an interface, which would put an indirect call into
// every measured operation.

type lookupData[T comparable] struct{ members, queries []T }

func makeLookupData[T comparable](size int, key func(uint64) T) lookupData[T] {
	d := lookupData[T]{members: make([]T, size), queries: make([]T, 0, 2*size)}
	for i := range d.members {
		d.members[i] = key(uint64(i)) //nolint:gosec
	}
	for i := range size {
		d.queries = append(d.queries, d.members[(i*13+7)%size], key(uint64(size+i))) //nolint:gosec
	}
	return d
}

func lookupProd[T comparable](size int, key func(uint64) T) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		d := makeLookupData(size, key)
		s := set3.EmptyWithCapacity[T](uint32(size)) //nolint:gosec
		for _, k := range d.members {
			s.Add(k)
		}
		j := 0
		return rtcompare.Candidate{Name: "prod", Batch: func(n uint64) {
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

func lookupRuntime[T comparable](size int, key func(uint64) T) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		d := makeLookupData(size, key)
		s := set3.EmptyWithCapacityAndHashFunction[T](uint32(size), RuntimeHasher[T]()) //nolint:gosec
		for _, k := range d.members {
			s.Add(k)
		}
		j := 0
		return rtcompare.Candidate{Name: "runtime", Batch: func(n uint64) {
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

func lookupOnecall[T comparable](size int, key func(uint64) T) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		d := makeLookupData(size, key)
		s := onecall.EmptyWithCapacity[T](uint32(size)) //nolint:gosec
		for _, k := range d.members {
			s.Add(k)
		}
		j := 0
		return rtcompare.Candidate{Name: "onecall", Batch: func(n uint64) {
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

func lookupThreecall[T comparable](size int, key func(uint64) T) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		d := makeLookupData(size, key)
		s := threecall.EmptyWithCapacity[T](uint32(size)) //nolint:gosec
		for _, k := range d.members {
			s.Add(k)
		}
		j := 0
		return rtcompare.Candidate{Name: "threecall", Batch: func(n uint64) {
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

func lookupDirect64(size int) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		d := makeLookupData(size, uint64Key)
		s := direct64.EmptyWithCapacity[uint64](uint32(size)) //nolint:gosec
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

func lookupDirectStr(size int) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		d := makeLookupData(size, stringKey)
		s := directstr.EmptyWithCapacity[string](uint32(size)) //nolint:gosec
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

// TestRtcompare_HashCallLookup answers what a user's membership tests gained
// when Set3 stopped calling its hash through a wrapper and started hashing
// 64-bit integers inline, and what is left to gain.
//
// It is the lookup half of phase 1 and 2 of the new_hasher plan. The builds
// compared are described at the top of this file; every one of them is checked
// to behave and allocate like the library by the tests in variants_test.go.
//
// For uint64 and 20-byte string keys at three sizes it compares, on a stream
// of half hits and half misses, prod against threecall and direct against
// prod, and for uint64 also prod against onecall. A positive delta means the
// first-named build is faster.
func TestRtcompare_HashCallLookup(t *testing.T) {
	var pairs []multiproc.Pair
	for _, size := range sizes() {
		name := func(what string) string { return fmt.Sprintf("lookup %s/%d", what, size) }
		pairs = append(pairs,
			measure.Pair(name("uint64 prod vs threecall"), lookupProd(size, uint64Key), lookupThreecall(size, uint64Key)),
			measure.Pair(name("uint64 prod vs onecall"), lookupProd(size, uint64Key), lookupOnecall(size, uint64Key)),
			measure.Pair(name("uint64 direct vs prod"), lookupDirect64(size), lookupProd(size, uint64Key)),
			measure.Pair(name("string prod vs threecall"), lookupProd(size, stringKey), lookupThreecall(size, stringKey)),
			measure.Pair(name("string direct vs prod"), lookupDirectStr(size), lookupProd(size, stringKey)))
	}
	runCapped(t, multiproc.Pairs(pairs...))
}

// TestRtcompare_HashBodyLookup answers whether Set3's own hash routines make a
// membership test faster than the Go runtime's would, called the same way.
//
// It belongs to the choice of hash routines, phase 3 of the new_hasher plan.
// The runtime's hasher runs inside the library, which for uint64 first looks
// whether to hash inline; onecall does not have that check.
//
// For uint64 and 20-byte string keys at three sizes it compares onecall with
// runtime. A positive delta means Set3's routine is faster.
func TestRtcompare_HashBodyLookup(t *testing.T) {
	var pairs []multiproc.Pair
	for _, size := range sizes() {
		pairs = append(pairs,
			measure.Pair(fmt.Sprintf("lookup uint64 onecall vs runtime/%d", size),
				lookupOnecall(size, uint64Key), lookupRuntime(size, uint64Key)),
			measure.Pair(fmt.Sprintf("lookup string onecall vs runtime/%d", size),
				lookupOnecall(size, stringKey), lookupRuntime(size, stringKey)))
	}
	runCapped(t, multiproc.Pairs(pairs...))
}

// maxProcesses keeps a run to a few hours; multiproc's default of up to 40
// would take most of a day for the whole package.
const maxProcesses = 16

// runCapped is measure.RunSuite with at most maxProcesses processes. A run that
// would have needed more to reach multiproc's default precision says so in the
// last line of its summary.
func runCapped(t *testing.T, suite func(*multiproc.Process) error) {
	t.Helper()
	opt := measure.ProcessOptions(t)
	if !testing.Short() {
		opt.MaxProcesses = maxProcesses
	}
	res := measure.RunSuiteWith(t, opt, suite)
	if !res.Child {
		t.Log("\n" + measure.Summary(res))
		t.Log("\n" + res.String())
	}
}

// keyTable maps every element ID the workload streams for size can use to its
// key, so that the replay reads a key instead of computing one.
//
// key receives the 64-bit key workload derives from the ID. A key function that
// cannot keep 64 bits apart needs idTable.
func keyTable[T any](size int, cfg workload.Config, key func(uint64) T) ([]T, error) {
	return idTable(size, cfg, func(id uint64) T { return key(cfg.Key(uint32(id))) }) //nolint:gosec
}

// idTable is keyTable for key functions that need the small, consecutive ID
// itself: those of 32-bit types, which would repeat keys otherwise, and
// pointerKey, which allocates an object per ID.
func idTable[T any](size int, cfg workload.Config, key func(uint64) T) ([]T, error) {
	var maxID uint32
	for _, stream := range []func(int, workload.Config) ([]workload.Op, error){workload.Build, workload.Cycle} {
		ops, err := stream(size, cfg)
		if err != nil {
			return nil, fmt.Errorf("workload stream: %w", err)
		}
		for _, op := range ops {
			maxID = max(maxID, op.ID)
		}
	}
	table := make([]T, maxID+1)
	for id := range table {
		table[id] = key(uint64(id)) //nolint:gosec
	}
	return table, nil
}

// The workload structures, again one per build so that Add and Remove are
// static calls in the replay loop.

func prodStructure[T comparable](size int, table []T) workload.Structure[*set3.Set3[T]] {
	return workload.Structure[*set3.Set3[T]]{
		Name: "prod",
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
}

func threecallStructure[T comparable](size int, table []T) workload.Structure[*threecall.Set3[T]] {
	return workload.Structure[*threecall.Set3[T]]{
		Name: "threecall",
		New:  func() *threecall.Set3[T] { return threecall.EmptyWithCapacity[T](uint32(size)) }, //nolint:gosec
		Apply: func(s *threecall.Set3[T], run []workload.Op) {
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

func direct64Structure(size int, table []uint64) workload.Structure[*direct64.Set3[uint64]] {
	return workload.Structure[*direct64.Set3[uint64]]{
		Name: "direct",
		New:  func() *direct64.Set3[uint64] { return direct64.EmptyWithCapacity[uint64](uint32(size)) }, //nolint:gosec
		Apply: func(s *direct64.Set3[uint64], run []workload.Op) {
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

func directStrStructure(size int, table []string) workload.Structure[*directstr.Set3[string]] {
	return workload.Structure[*directstr.Set3[string]]{
		Name: "direct",
		New:  func() *directstr.Set3[string] { return directstr.EmptyWithCapacity[string](uint32(size)) }, //nolint:gosec
		Apply: func(s *directstr.Set3[string], run []workload.Op) {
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

func workloadOptions(cfg workload.Config) workload.Options {
	opt := workload.Options{Config: cfg, SteadyState: measure.Options()}
	if testing.Short() {
		opt.Build = measure.Options()
	}
	return opt
}

// mutationSuites returns the comparisons of prod against threecall and of
// direct against prod for one key type and size, each in the steady state and
// for a build.
func mutationSuites[T comparable, D any](t *testing.T, kind string, size int, key func(uint64) T,
	direct func([]T) workload.Structure[D]) []func(*multiproc.Process) error {
	t.Helper()
	var cfg workload.Config
	table, err := keyTable(size, cfg, key)
	if err != nil {
		t.Fatalf("%s/%d: %v", kind, size, err)
	}
	name := func(what string) string { return fmt.Sprintf("mutate %s/%d %s", kind, size, what) }
	opt := workloadOptions(cfg)
	return []func(*multiproc.Process) error{
		workload.Suite(name("prod vs threecall"), size, prodStructure(size, table), threecallStructure(size, table), opt),
		workload.Suite(name("direct vs prod"), size, direct(table), prodStructure(size, table), opt),
	}
}

// TestRtcompare_HashCallMutation is the mutating half of
// TestRtcompare_HashCallLookup: what the way Set3 calls its hash costs Add and
// Remove, once the set holds its working set and while it is built up to it.
//
// It belongs to phase 1 and 2 of the new_hasher plan and compares the same
// builds, under rtcompare's workload streams, which end where they began and
// never remove what they did not add.
//
// For uint64 and 20-byte string keys at three sizes it compares prod against
// threecall and direct against prod, each as a steady-state comparison per
// operation and a build comparison per whole build. A positive delta means the
// first-named build is faster.
func TestRtcompare_HashCallMutation(t *testing.T) {
	var suites []func(*multiproc.Process) error
	for _, size := range sizes() {
		suites = append(suites, mutationSuites(t, "uint64", size, uint64Key,
			func(table []uint64) workload.Structure[*direct64.Set3[uint64]] { return direct64Structure(size, table) })...)
		suites = append(suites, mutationSuites(t, "string", size, stringKey,
			func(table []string) workload.Structure[*directstr.Set3[string]] {
				return directStrStructure(size, table)
			})...)
	}
	runCapped(t, multiproc.Suites(suites...))
}
