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
	"hash/maphash"
	"strconv"
	"testing"
	"unsafe"

	set3 "github.com/TomTonic/Set3"
	"github.com/TomTonic/Set3/lab/inlining/direct32"
	"github.com/TomTonic/Set3/lab/inlining/direct64"
	"github.com/TomTonic/Set3/lab/inlining/directstr"
	"github.com/TomTonic/Set3/lab/inlining/onecall"
	"github.com/TomTonic/Set3/lab/inlining/threecall"
	"github.com/TomTonic/rtcompare"
)

// TestRuntimeHasherIsTheMapHasher makes sure the reference in the inlining
// experiment really is the Go runtime's own hasher, the one map[T]struct{}
// uses, and not whatever happens to sit at the offset RuntimeHasher reads.
//
// RuntimeHasher reads the key hasher out of the map type by a mirrored
// layout of internal/abi.MapType. hash/maphash.Comparable reaches the same
// function through the supported route, so the two must agree on every value
// under the same seed; a Go release that moves the field fails here instead
// of producing a silently meaningless comparison.
func TestRuntimeHasherIsTheMapHasher(t *testing.T) {
	if unsafe.Sizeof(uintptr(0)) != 8 {
		t.Skip("the mirrored layout and the seed handling assume a 64-bit platform")
	}
	seed := maphash.MakeSeed()
	raw := *(*uint64)(unsafe.Pointer(&seed)) //nolint:gosec // maphash.Seed is struct{ s uint64 }
	u64, str := RuntimeHasher[uint64](), RuntimeHasher[string]()
	rng := rtcompare.NewDPRNG(0x7a5_4a5)
	for range 1000 {
		v := rng.Uint64()
		if got, want := u64(unsafe.Pointer(&v), raw), maphash.Comparable(seed, v); got != want { //nolint:gosec
			t.Fatalf("uint64 %#x: RuntimeHasher gives %#x, maphash.Comparable %#x", v, got, want)
		}
		s := strconv.FormatUint(v, 36)
		if got, want := str(unsafe.Pointer(&s), raw), maphash.Comparable(seed, s); got != want { //nolint:gosec
			t.Fatalf("string %q: RuntimeHasher gives %#x, maphash.Comparable %#x", s, got, want)
		}
	}
}

// container is what the variant check needs from each build of Set3.
type container[T comparable] interface {
	Add(T)
	Remove(T) bool
	Contains(T) bool
	Size() uint32
}

// checkAgainstMap replays a random stream of adds and removes on c and on a
// map, and fails as soon as the two disagree about membership or size.
func checkAgainstMap[T comparable](t *testing.T, name string, c container[T], key func(uint64) T) {
	t.Helper()
	ref := map[T]bool{}
	rng := rtcompare.NewDPRNG(0x5e7_c0de)
	for i := range 200_000 {
		k := key(rng.Uint64() % 5000)
		if rng.Uint64()%3 == 0 {
			c.Remove(k)
			delete(ref, k)
		} else {
			c.Add(k)
			ref[k] = true
		}
		if c.Contains(k) != ref[k] || int(c.Size()) != len(ref) {
			t.Fatalf("%s: after operation %d on %v the set disagrees with a map", name, i, k)
		}
	}
	for id := range uint64(5000) {
		if k := key(id); c.Contains(k) != ref[k] {
			t.Fatalf("%s: final membership of %v disagrees with a map", name, k)
		}
	}
}

// TestVariantsBehaveAsTheLibrary makes sure every build of Set3 the inlining
// experiment times is a working set: one that loses elements would be fast
// for the wrong reason.
//
// The variants are generated copies of the library that differ only in how
// they call the hash, plus the library itself with the runtime's hasher
// swapped in. Each replays the same random stream of adds and removes, small
// enough to grow, rehash and fill with tombstones, against a map.
func TestVariantsBehaveAsTheLibrary(t *testing.T) {
	u := func(id uint64) uint64 { return id * 0x9e3779b97f4a7c15 }
	s := func(id uint64) string { return stringKey(id) }
	checkAgainstMap[uint64](t, "library", set3.Empty[uint64](), u)
	checkAgainstMap[uint64](t, "runtime hasher", set3.EmptyWithCapacityAndHashFunction[uint64](0, RuntimeHasher[uint64]()), u)
	checkAgainstMap[uint64](t, "onecall", onecall.Empty[uint64](), u)
	checkAgainstMap[uint64](t, "threecall", threecall.Empty[uint64](), u)
	checkAgainstMap[uint64](t, "direct64", direct64.Empty[uint64](), u)
	checkAgainstMap[float64](t, "library float64", set3.Empty[float64](), floatKey)
	checkAgainstMap[float32](t, "library float32", set3.Empty[float32](), float32Key)
	checkAgainstMap[float64](t, "onecall float64", onecall.Empty[float64](), floatKey)
	checkAgainstMap[float32](t, "onecall float32", onecall.Empty[float32](), float32Key)
	checkAgainstMap[*pointee](t, "library pointer", set3.Empty[*pointee](), pointerKey)
	checkAgainstMap[*pointee](t, "onecall pointer", onecall.Empty[*pointee](), pointerKey)
	checkAgainstMap[uint32](t, "library uint32", set3.Empty[uint32](), uint32Key)
	checkAgainstMap[uint32](t, "onecall uint32", onecall.Empty[uint32](), uint32Key)
	checkAgainstMap[uint32](t, "direct32", direct32.Empty[uint32](), uint32Key)
	checkAgainstMap[string](t, "runtime hasher string", set3.EmptyWithCapacityAndHashFunction[string](0, RuntimeHasher[string]()), s)
	checkAgainstMap[string](t, "onecall string", onecall.Empty[string](), s)
	checkAgainstMap[string](t, "threecall string", threecall.Empty[string](), s)
	checkAgainstMap[string](t, "directstr", directstr.Empty[string](), s)
}

// TestVariantsDoNotAllocate makes sure no variant pays for a heap allocation
// the library does not: a key that escapes through a rewritten hash call
// costs an allocation per operation and would swamp what is being measured.
//
// It runs Contains, and Add of an element already present, on a populated
// set of each variant and requires zero allocations.
func TestVariantsDoNotAllocate(t *testing.T) {
	check := func(name string, ops func()) {
		if n := testing.AllocsPerRun(1000, ops); n != 0 {
			t.Errorf("%s allocates %.1f times per run", name, n)
		}
	}
	var k uint64 = 42
	s := "usr-0123456789abcdef"
	lib, rt, one, d64 := set3.Empty[uint64](), set3.EmptyWithCapacityAndHashFunction[uint64](0, RuntimeHasher[uint64]()), onecall.Empty[uint64](), direct64.Empty[uint64]()
	libS, rtS, oneS, dS := set3.Empty[string](), set3.EmptyWithCapacityAndHashFunction[string](0, RuntimeHasher[string]()), onecall.Empty[string](), directstr.Empty[string]()
	lib.Add(k)
	rt.Add(k)
	one.Add(k)
	d64.Add(k)
	libS.Add(s)
	rtS.Add(s)
	oneS.Add(s)
	dS.Add(s)
	check("library", func() { lib.Add(k); _ = lib.Contains(k) })
	check("runtime hasher", func() { rt.Add(k); _ = rt.Contains(k) })
	check("onecall", func() { one.Add(k); _ = one.Contains(k) })
	check("direct64", func() { d64.Add(k); _ = d64.Contains(k) })
	check("library string", func() { libS.Add(s); _ = libS.Contains(s) })
	check("runtime hasher string", func() { rtS.Add(s); _ = rtS.Contains(s) })
	check("onecall string", func() { oneS.Add(s); _ = oneS.Contains(s) })
	check("directstr", func() { dS.Add(s); _ = dS.Contains(s) })
	three, threeS := threecall.From(k), threecall.From(s)
	check("threecall", func() { three.Add(k); _ = three.Contains(k) })
	d32, one32 := direct32.From[uint32](42), onecall.From[uint32](42)
	check("direct32", func() { d32.Add(42); _ = d32.Contains(42) })
	check("onecall uint32", func() { one32.Add(42); _ = one32.Contains(42) })
	check("threecall string", func() { threeS.Add(s); _ = threeS.Contains(s) })
}
