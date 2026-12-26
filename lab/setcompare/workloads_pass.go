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
	"fmt"
	"math"

	set3 "github.com/TomTonic/Set3"
)

// This file holds the whole-pass workloads: one batch operation builds a fresh
// container, runs a complete pass over it, and throws it away. They allocate,
// so they run with a collection between batches and the collector left on; see
// Workload.Allocating.
//
// The unit for all of them is per logical item, not per pass, which is what
// Workload.ItemsPerOp converts.

// Two things matter here that do not matter for a container that lives on.
//
// The pass itself is a function of its own, not a loop body in the batch
// closure; only the graph traversal, which has no small sizes, is. In real code a set lives in some function, and a small set or map that
// does not leave its function is kept on the stack by the compiler, which is most
// of its cost. Inside a closure within a generic function the compiler does not
// manage that for Set3, and the suite would report a cost nobody pays. The
// functions are not inlined, for the same reason.
// TestLocalSetsStayOnTheStack checks the outcome.
//
// And a small pass gets a new input every time, from a pool. A real program joins
// different rows each time; the same fifty rows over and over would be learnt by
// the branch predictor.

// poolItems is how many items the inputs of a small pass hold together.
const poolItems = 8192

// inputPool holds the inputs of consecutive passes, back to back.
type inputPool[T comparable] struct {
	items   []T
	perPass int
}

// passesFor returns how many different inputs a workload prepares when one pass
// reads perPass items: a power of two, and one for passes that are long enough by
// themselves.
func passesFor(perPass int) int {
	passes := 1
	for 2*passes*perPass <= poolItems {
		passes *= 2
	}
	return passes
}

// input returns the input of the i-th pass, starting over at the end of the pool.
func (p inputPool[T]) input(i uint64) []T {
	passes := uint64(len(p.items) / p.perPass) //nolint:gosec
	at := int(i&(passes-1)) * p.perPass        //nolint:gosec
	return p.items[at : at+p.perPass]
}

// buildFillWorkload measures filling a container with a known set of distinct
// keys and handing it to the caller, either starting at the right capacity
// (presized) or from an empty one that has to grow (presized == false).
//
// The two variants answer different questions. Presized is the steady cost of
// insertion with no rehashing anywhere in it, which is the number to quote for
// a bulk load. Growing includes the whole rehash cascade from the default
// capacity of 14 up to the final size, amortised over the elements — that is
// the number the README's fill chart shows, and the one most programs actually
// pay because most programs do not know the size in advance.
func buildFillWorkload[T comparable](w *Workload, mk keyMaker[T], size int, presized bool) *Workload {
	passes := passesFor(size)
	keys := inputPool[T]{buildKeys(mk, memberDomain, passes*size), size}
	w.ItemsPerOp = float64(size)
	w.Allocating = true

	fillS, fillM := fillSet[T], fillMap[T]
	if presized {
		fillS, fillM = fillSetPresized[T], fillMapPresized[T]
	}

	var posSet, posMap uint64
	w.Set3Batch = func(n uint64) {
		var acc uint64
		for range n {
			acc += uint64(fillS(keys.input(posSet)).Size())
			posSet++
		}
		sink += acc
	}
	w.MapBatch = func(n uint64) {
		var acc uint64
		for range n {
			acc += uint64(len(fillM(keys.input(posMap))))
			posMap++
		}
		sink += acc
	}
	w.Verify = func() error {
		for i := range uint64(passes) { //nolint:gosec
			s, m := fillS(keys.input(i)), fillM(keys.input(i))
			if err := sameSize("fill", int(s.Size()), len(m), size); err != nil {
				return err
			}
			if err := sameContents(s, m); err != nil {
				return fmt.Errorf("fill: %w", err)
			}
		}
		return nil
	}
	w.Release = func() { keys.items = nil }
	return w
}

// fillSet is the growing fill of a Set3.
//
//go:noinline
func fillSet[T comparable](keys []T) *set3.Set3[T] {
	s := set3.Empty[T]()
	for _, k := range keys {
		s.Add(k)
	}
	return s
}

// fillMap is the growing fill of a map.
//
//go:noinline
func fillMap[T comparable](keys []T) map[T]struct{} {
	m := make(map[T]struct{})
	for _, k := range keys {
		m[k] = struct{}{}
	}
	return m
}

// fillSetPresized is the fill of a Set3 whose size is known.
//
//go:noinline
func fillSetPresized[T comparable](keys []T) *set3.Set3[T] {
	s := set3.EmptyWithCapacity[T](uint32(len(keys))) //nolint:gosec
	for _, k := range keys {
		s.Add(k)
	}
	return s
}

// fillMapPresized is the fill of a map whose size is known.
//
//go:noinline
func fillMapPresized[T comparable](keys []T) map[T]struct{} {
	m := make(map[T]struct{}, len(keys))
	for _, k := range keys {
		m[k] = struct{}{}
	}
	return m
}

// mapGroupSize is how many elements a map holds before it needs a table. Up to
// there a local map lives on the stack, as an Empty set does up to 14 elements,
// and a pass allocates nothing on either side.
const mapGroupSize = 8

// joinProbesPerRow is how many rows the join probes per row it builds from.
// Joins build from the smaller input; ten is a cautious choice between the
// inputs of about equal size and the factors of hundreds that databases see.
const joinProbesPerRow = 10

// joinHitRatio is the share of probed rows that find a partner. Most joins filter:
// the build side is what a condition has left over.
const joinHitRatio = 0.20

// buildJoinWorkload measures a hash join, or in set terms a semi-join: put the
// keys of the smaller input into a set, then go through the larger input and
// count the rows whose key is in it.
//
// One set in six is built once and then probed like this, whether the code calls
// it a join, a filter or "the ids we already have". The workload differs
// from the lookup workloads in paying for the set too, and in the misses, which
// are the majority. A row's key may occur several times among the probed rows, as
// a foreign key does.
//
// The set is local and starts empty, since three out of four such sets are
// created without a size.
func buildJoinWorkload[T comparable](w *Workload, mk keyMaker[T], size int) *Workload {
	const missesPerRow = 4 // distinct keys without a partner, per row built
	probesPerPass := joinProbesPerRow * size
	passes := passesFor(size + probesPerPass)
	build := inputPool[T]{buildKeys(mk, memberDomain, passes*size), size}
	misses := buildKeys(mk, missDomain, missesPerRow*size)
	probe := inputPool[T]{make([]T, 0, passes*probesPerPass), probesPerPass}
	rng := newSplitmix(0x5eed_5ca1_ab1e_0005)
	for pass := range uint64(passes) { //nolint:gosec
		members := build.input(pass)
		for range probesPerPass {
			from := misses
			if rng.float64() < joinHitRatio {
				from = members
			}
			probe.items = append(probe.items, from[rng.uint32n(uint32(len(from)))]) //nolint:gosec
		}
	}
	w.ItemsPerOp = float64(size + probesPerPass)
	w.Allocating = size > mapGroupSize

	var posSet, posMap uint64
	w.Set3Batch = func(n uint64) {
		var acc uint64
		for range n {
			acc += joinSet(build.input(posSet), probe.input(posSet))
			posSet++
		}
		sink += acc
	}
	w.MapBatch = func(n uint64) {
		var acc uint64
		for range n {
			acc += joinMap(build.input(posMap), probe.input(posMap))
			posMap++
		}
		sink += acc
	}
	w.Verify = func() error {
		var hits uint64
		for i := range uint64(passes) { //nolint:gosec
			fromSet, fromMap := joinSet(build.input(i), probe.input(i)), joinMap(build.input(i), probe.input(i))
			if fromSet != fromMap {
				return fmt.Errorf("join: Set3 matched %d rows, the map matched %d", fromSet, fromMap)
			}
			hits += fromSet
		}
		if ratio := float64(hits) / float64(passes*probesPerPass); math.Abs(ratio-joinHitRatio) > 0.05 {
			return fmt.Errorf("join: %.3f of the rows matched, expected about %.2f", ratio, joinHitRatio)
		}
		return nil
	}
	w.Release = func() { build.items, probe.items = nil, nil }
	return w
}

// joinSet counts the probed rows that have a partner, with a Set3.
//
//go:noinline
func joinSet[T comparable](build, probe []T) uint64 {
	s := set3.Empty[T]()
	for _, k := range build {
		s.Add(k)
	}
	var hits uint64
	for _, k := range probe {
		if s.Contains(k) {
			hits++
		}
	}
	return hits
}

// joinMap counts the probed rows that have a partner, with a map.
//
//go:noinline
func joinMap[T comparable](build, probe []T) uint64 {
	m := make(map[T]struct{})
	for _, k := range build {
		m[k] = struct{}{}
	}
	var hits uint64
	for _, k := range probe {
		if _, ok := m[k]; ok {
			hits++
		}
	}
	return hits
}

// buildDedupWorkload measures deduplicating a skewed stream, in the shape a
// deduplicator that has to emit the new keys must use: ask first, insert only
// on a miss.
//
// The stream is twice the key space long and heavily skewed, so a small head
// of keys recurs constantly and stays cache-resident while the tail is seen
// once. That skew is the whole point: on a uniform stream every probe is a
// cache miss and the comparison degenerates into a memory latency measurement
// that says nothing about either implementation.
func buildDedupWorkload[T comparable](w *Workload, mk keyMaker[T], size int) *Workload {
	passes := passesFor(2 * size)
	members := inputPool[T]{buildKeys(mk, memberDomain, passes*size), size}
	stream := inputPool[T]{make([]T, 0, passes*2*size), 2 * size}
	rng := newSplitmix(0x5eed_5ca1_ab1e_0002)
	for pass := range uint64(passes) { //nolint:gosec
		stream.items = append(stream.items, zipfStream(members.input(pass), 2*size, rng)...)
	}
	w.ItemsPerOp = float64(2 * size)
	w.Allocating = size > mapGroupSize

	var posSet, posMap uint64
	w.Set3Batch = func(n uint64) {
		var acc uint64
		for range n {
			acc += dedupSet(stream.input(posSet))
			posSet++
		}
		sink += acc
	}
	w.MapBatch = func(n uint64) {
		var acc uint64
		for range n {
			acc += dedupMap(stream.input(posMap))
			posMap++
		}
		sink += acc
	}
	w.Verify = func() error {
		for i := range uint64(passes) { //nolint:gosec
			fromSet, fromMap := dedupSet(stream.input(i)), dedupMap(stream.input(i))
			if fromSet != fromMap {
				return fmt.Errorf("dedup: Set3 emitted %d new keys, map emitted %d", fromSet, fromMap)
			}
			if fromSet == 0 || fromSet > uint64(size) { //nolint:gosec
				return fmt.Errorf("dedup: %d new keys out of %d possible ones", fromSet, size)
			}
		}
		return nil
	}
	w.Release = func() { stream.items = nil }
	return w
}

// dedupSet counts the distinct elements of a stream, with a Set3.
//
//go:noinline
func dedupSet[T comparable](stream []T) uint64 {
	s := set3.Empty[T]()
	var fresh uint64
	for _, e := range stream {
		if !s.Contains(e) {
			s.Add(e)
			fresh++
		}
	}
	return fresh
}

// dedupMap counts the distinct elements of a stream, with a map.
//
//go:noinline
func dedupMap[T comparable](stream []T) uint64 {
	m := make(map[T]struct{})
	var fresh uint64
	for _, e := range stream {
		if _, ok := m[e]; !ok {
			m[e] = struct{}{}
			fresh++
		}
	}
	return fresh
}

// buildIntersectWorkload measures intersecting two equally sized sets that
// overlap in a fifth of their elements, which is roughly what an inverted-index
// AND query looks like when neither term is rare.
//
// This is the one workload that compares an API against hand-written code
// rather than an operation against an operation. Set3 offers Intersect; a map
// user writes the loop, and the loop written here is the one they would write:
// iterate the smaller side, probe the larger, collect into a result sized from
// the smaller side. That is also exactly what Set3.Intersect does internally,
// with one difference that the measurement will show — Set3 iterates through
// ImmutableRange, which copies the smaller table before walking it.
func buildIntersectWorkload[T comparable](w *Workload, mk keyMaker[T], size int) *Workload {
	left := buildKeys(mk, memberDomain, size)
	right := make([]T, size)
	disjoint := buildKeys(mk, secondDomain, size)
	for i := range right {
		if i%5 == 0 { // 20% overlap
			right[i] = left[i]
		} else {
			right[i] = disjoint[i]
		}
	}

	var setA, setB *set3.Set3[T]
	var mapA, mapB map[T]struct{}
	inBuildOrder(func() {
		setA = set3.FromArray(left)
		setB = set3.FromArray(right)
	}, func() {
		mapA = make(map[T]struct{}, size)
		mapB = make(map[T]struct{}, size)
		for _, k := range left {
			mapA[k] = struct{}{}
		}
		for _, k := range right {
			mapB[k] = struct{}{}
		}
	})

	w.ItemsPerOp = float64(size)
	w.Allocating = true

	w.Set3Batch = func(n uint64) {
		var acc uint64
		for range n {
			acc += uint64(setA.Intersect(setB).Size())
		}
		sink += acc
	}
	w.MapBatch = func(n uint64) {
		var acc uint64
		for range n {
			acc += uint64(len(intersectMaps(mapA, mapB)))
		}
		sink += acc
	}
	w.Verify = func() error {
		got := int(setA.Intersect(setB).Size())
		want := len(intersectMaps(mapA, mapB))
		if got != want {
			return fmt.Errorf("intersect: Set3 found %d common elements, the map loop found %d", got, want)
		}
		if want == 0 {
			return fmt.Errorf("intersect: the two operands do not overlap at all, so the workload measures nothing")
		}
		return nil
	}
	w.Release = func() {
		left, right, disjoint = nil, nil, nil
		setA, setB, mapA, mapB = nil, nil, nil, nil
	}
	return w
}

// intersectMaps is the intersection a map user writes by hand.
//
//go:noinline
func intersectMaps[T comparable](a, b map[T]struct{}) map[T]struct{} {
	small, big := a, b
	if len(b) <= len(a) {
		small, big = b, a
	}
	result := make(map[T]struct{}, len(small))
	for k := range small {
		if _, ok := big[k]; ok {
			result[k] = struct{}{}
		}
	}
	return result
}

// buildIterateWorkload measures walking every element of a populated container
// once, as a flush, an export or a checkpoint does.
//
// Set3 is compared through MutableRange, the iterator that walks the table in
// place. Its sibling ImmutableRange copies the whole table before yielding
// anything, which is a different operation and would not be a fair comparison
// against ranging over a map — that cost shows up in the intersect workload
// instead, where the library uses it internally.
//
// Both sides fold each element through the same folder, so that the loop body
// is not empty and the comparison is between the two traversals rather than
// between two ways of doing nothing.
func buildIterateWorkload[T comparable](w *Workload, mk keyMaker[T], fold folder[T], size int) *Workload {
	keys := buildKeys(mk, memberDomain, size)
	var s *set3.Set3[T]
	var m map[T]struct{}
	inBuildOrder(func() { s = set3.FromArray(keys) }, func() {
		m = make(map[T]struct{}, size)
		for _, k := range keys {
			m[k] = struct{}{}
		}
	})

	w.ItemsPerOp = float64(size)
	// Not allocating, despite appearances. MutableRange returns a closure per
	// pass, which looks like an allocation and is not: the compiler keeps it on
	// the stack because range-over-func consumes it immediately, and the suite
	// measures zero bytes per operation for this workload. The distinction is
	// not cosmetic — see collectOptionsFor for what declaring it allocating
	// costs, and auditAllocationFlag for what catches the mistake.
	w.Allocating = false

	// The accumulator lives in a one-element slice rather than in a local, on
	// both sides, and that is not a style choice.
	//
	// A local captured by the range-over-func closure is normally kept in a
	// register: the compiler proves the closure does not escape because
	// range-over-func consumes it immediately. Under a profile that made the
	// batch an indirect call, it stopped proving that — the closure escaped,
	// the local moved to the heap with it, and every accumulation became a
	// heap write. The map side ranges the language construct and has no
	// closure, so it was unaffected, and the measured difference moved by up to
	// 24 percentage points for a reason that lived entirely in this file.
	//
	// A slice element is already heap memory in every build, so both sides do
	// the same store to the same cache line whatever the compiler decides. It
	// costs one L1 write per element on each side and it does not move.
	accSet := make([]uint64, 1)
	accMap := make([]uint64, 1)
	w.Set3Batch = func(n uint64) {
		for range n {
			for e := range s.MutableRange() {
				accSet[0] ^= fold(e)
			}
		}
		sink += accSet[0]
	}
	w.MapBatch = func(n uint64) {
		for range n {
			for e := range m {
				accMap[0] ^= fold(e)
			}
		}
		sink += accMap[0]
	}
	w.Verify = func() error {
		var fromSet, fromMap uint64
		var seenSet, seenMap int
		for e := range s.MutableRange() {
			fromSet ^= fold(e)
			seenSet++
		}
		for e := range m {
			fromMap ^= fold(e)
			seenMap++
		}
		if fromSet != fromMap || seenSet != seenMap {
			return fmt.Errorf("iterate: Set3 yielded %d elements folding to %#x, the map yielded %d folding to %#x",
				seenSet, fromSet, seenMap, fromMap)
		}
		return sameSize("iterate", seenSet, seenMap, size)
	}
	w.Release = func() {
		keys = nil
		s = nil
		m = nil
	}
	return w
}

// buildGraphWorkload measures a breadth-first traversal of a random 4-regular
// graph that uses the container as its visited set, with a fresh set per
// traversal.
//
// It is the most realistic workload here and the least isolated one, in the
// same breath. Realistic, because a visited set is the single most common use
// of a set in ordinary code, and because the keys are dense small integers —
// node ids, not the well-spread random values every other workload uses, which
// is a genuinely harder case for a hash function. Least isolated, because the
// queue, the successor lookups and the loop are shared overhead that both
// candidates carry equally: they cannot flip the sign of the result but they
// do shrink it. Read this row as "how much faster does the traversal get",
// not "how much faster is the set".
//
// Node ids are uint64, so this scenario is registered for that key type only.
func buildGraphWorkload(w *Workload, size int) *Workload {
	const degree = 4
	rng := newSplitmix(0x5eed_5ca1_ab1e_0003)
	succ := make([]uint32, size*degree)
	for i := range succ {
		succ[i] = rng.uint32n(uint32(size)) //nolint:gosec
	}
	queue := make([]uint32, 0, size)

	// One dry run over a bitmap establishes how many edges a traversal
	// examines, which is what the per-edge cost is divided by. The graph is
	// fixed, so this is deterministic and measuring it once is enough.
	seen := make([]bool, size)
	edges := traverse(succ, queue, degree, func(u uint64) bool {
		if seen[u] {
			return false
		}
		seen[u] = true
		return true
	})
	seen = nil

	w.ItemsPerOp = float64(edges)
	w.Allocating = true

	w.Set3Batch = func(n uint64) {
		var acc uint64
		for range n {
			visited := set3.EmptyWithCapacity[uint64](uint32(size)) //nolint:gosec
			acc += uint64(traverse(succ, queue, degree, func(u uint64) bool {
				if visited.Contains(u) {
					return false
				}
				visited.Add(u)
				return true
			}))
		}
		sink += acc
	}
	w.MapBatch = func(n uint64) {
		var acc uint64
		for range n {
			visited := make(map[uint64]struct{}, size)
			acc += uint64(traverse(succ, queue, degree, func(u uint64) bool {
				if _, ok := visited[u]; ok {
					return false
				}
				visited[u] = struct{}{}
				return true
			}))
		}
		sink += acc
	}
	w.Verify = func() error {
		visited := set3.EmptyWithCapacity[uint64](uint32(size)) //nolint:gosec
		fromSet := traverse(succ, queue, degree, func(u uint64) bool {
			if visited.Contains(u) {
				return false
			}
			visited.Add(u)
			return true
		})
		seen := make(map[uint64]struct{}, size)
		fromMap := traverse(succ, queue, degree, func(u uint64) bool {
			if _, ok := seen[u]; ok {
				return false
			}
			seen[u] = struct{}{}
			return true
		})
		if fromSet != fromMap || int(visited.Size()) != len(seen) {
			return fmt.Errorf("graph: Set3 walked %d edges reaching %d nodes, the map walked %d reaching %d",
				fromSet, visited.Size(), fromMap, len(seen))
		}
		if fromSet != edges {
			return fmt.Errorf("graph: traversal is not deterministic, %d edges now against %d at setup", fromSet, edges)
		}
		return nil
	}
	w.Release = func() {
		succ = nil
		queue = nil
	}
	return w
}

// traverse runs the breadth-first walk from node zero and returns the number
// of edges it examined. visit reports whether the node was newly discovered;
// it is where the container under test lives, and it is what stops the walk
// from revisiting.
//
// The queue buffer is passed in and re-sliced rather than allocated here, so
// that the traversal itself does not allocate and the only allocation inside a
// batch is the visited container, which is the thing being compared. It is
// large enough for every node, so the append never reallocates.
func traverse(succ []uint32, queue []uint32, degree int, visit func(uint64) bool) int {
	queue = queue[:0]
	if !visit(0) {
		return 0
	}
	queue = append(queue, 0)
	edges := 0
	for head := 0; head < len(queue); head++ {
		base := int(queue[head]) * degree
		for _, next := range succ[base : base+degree] {
			edges++
			if visit(uint64(next)) {
				queue = append(queue, next)
			}
		}
	}
	return edges
}

// sameSize is the check every whole-pass workload ends with: both containers
// hold the same number of elements, and that number is the one the workload
// was built for. A workload that quietly degenerated — a key generator that
// collided, a stream that turned out to hold one distinct value — would
// otherwise be measured happily and reported as a result.
func sameSize(what string, got, want, expected int) error {
	if got != want {
		return fmt.Errorf("%s: Set3 holds %d elements, the map holds %d", what, got, want)
	}
	if got != expected {
		return fmt.Errorf("%s: both hold %d elements, expected %d", what, got, expected)
	}
	return nil
}
