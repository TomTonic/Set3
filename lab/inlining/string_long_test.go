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
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
	"github.com/TomTonic/Set3/lab/hashalt"
	"github.com/TomTonic/Set3/lab/measure"
	"github.com/TomTonic/rtcompare/multiproc"
)

// longMixedString makes strings of 8 to 256 bytes in no predictable order.
func longMixedString(id uint64) string { return stringOfLength(8 + int(mix(id)%249))(id) } //nolint:gosec

// words3 and words5 are hashed as one block of memory, floats6 as six words.
type (
	words3  struct{ a, b, c uint64 }
	words5  struct{ a, b, c, d, e uint64 }
	floats6 struct{ a, b, c, d, e, f float64 }
)

func words3Key(id uint64) words3 { return words3{mix(id), id, mix(id + 1)} }

func words5Key(id uint64) words5 { return words5{mix(id), id, mix(id + 1), id + 2, id + 3} }

func floats6Key(id uint64) floats6 {
	x := float64(id)
	return floats6{x, x * 1.1, x + 0.5, 1 / (x + 1), x * x, -x}
}

// formerFloats6 returns what the library hashed floats6 with before its hash of
// 17 to 48 bytes went parallel.
func formerFloats6() hashing.HashFunction {
	return hashalt.ChainedWords6([6]uintptr{
		unsafe.Offsetof(floats6{}.a), unsafe.Offsetof(floats6{}.b), unsafe.Offsetof(floats6{}.c),
		unsafe.Offsetof(floats6{}.d), unsafe.Offsetof(floats6{}.e), unsafe.Offsetof(floats6{}.f),
	}, 0x3f)
}

// structPair compares the hash the library picks for T with its former one,
// which has to be reached in the same way.
func structPair[T comparable](name string, size int, key func(uint64) T, former hashing.HashFunction) multiproc.Pair {
	return measure.Pair(fmt.Sprintf("lookup %s par vs former/%d", name, size),
		lookupWithHash("par", size, key, hashing.MakeRuntimeHasher[T](1).Func()),
		lookupWithHash("former", size, key, former))
}

// TestFormerStructHashesAreTheLibrarysInShape makes sure the struct
// measurement compares like with like: the former hash of each struct type has
// to tell its values apart and treat equal floats as equal, as the library's does.
//
// It belongs to TestRtcompare_LongStrings.
//
// It hashes 10 000 values of each type and requires no collision, and the
// same hash for zero and negative zero.
func TestFormerStructHashesAreTheLibrarysInShape(t *testing.T) {
	seen := map[uint64]bool{}
	const n = 10_000
	for id := range uint64(n) {
		w3, w5, f6 := words3Key(id), words5Key(id), floats6Key(id)
		seen[hashalt.ChainedAsByteArray[words3](unsafe.Pointer(&w3), 1)] = true
		seen[hashalt.ChainedAsByteArray[words5](unsafe.Pointer(&w5), 1)] = true
		seen[formerFloats6()(unsafe.Pointer(&f6), 1)] = true
	}
	if len(seen) != 3*n {
		t.Errorf("%d values have %d hashes", 3*n, len(seen))
	}
	var zero, negative floats6
	*(*uint64)(unsafe.Pointer(&negative.c)) = 1 << 63
	if zero != negative || formerFloats6()(unsafe.Pointer(&zero), 1) != formerFloats6()(unsafe.Pointer(&negative), 1) {
		t.Error("zero and negative zero have different hashes")
	}
}

// TestRtcompare_LongStrings answers whether the library should hash strings
// longer than 48 bytes another way, from which length on, and what that costs
// short strings.
//
// It belongs to phase 3 of the new_hasher plan. The candidates are in
// lab/hashalt/strings_long.go; par is the library's hash. Go's map hash beat it by
// 27 % at 192 bytes in TestRtcompare_StringConfirm.
//
// In sets of 1024 it compares, a positive delta meaning the first-named is faster:
//   - StringWide and StringMaphash with par for 64 to 1024 bytes and for mixed
//     lengths of 8 to 256, in lookups that wait for each other, and for 100 and
//     256 bytes in lookups that do not;
//   - StringMaphash with par for 8 and 20 bytes, where both compute the same and
//     only the possible call differs;
//   - par with the former hash for 20 and 40 bytes, because par's lanes have
//     got other secrets since it was measured, and for three struct types;
//   - for the struct of three uint64, the former hash reached directly with the
//     same hash reached as the library does, through HashAsByteArray.
func TestRtcompare_LongStrings(t *testing.T) {
	const size = 1024
	wide, mh, par := hashalt.StringWide, hashalt.StringMaphash, hashalt.StringPar
	type kind struct {
		name string
		key  func(uint64) string
	}
	var chained []kind
	for _, n := range []int{64, 100, 128, 192, 256, 1024} {
		chained = append(chained, kind{fmt.Sprintf("len %d", n), stringOfLength(n)})
	}
	chained = append(chained, kind{"mixed 8-256", longMixedString})
	var pairs []multiproc.Pair
	for _, k := range chained {
		n := func(c string) string { return fmt.Sprintf("chained %s %s vs par/%d", k.name, c, size) }
		pairs = append(pairs,
			measure.Pair(n("wide"), chainedLookup("wide", size, k.key, wide), chainedLookup("par", size, k.key, par)),
			measure.Pair(n("maphash"), chainedLookup("maphash", size, k.key, mh), chainedLookup("par", size, k.key, par)))
	}
	lookup := func(length int, a string, fa hashing.HashFunction, b string, fb hashing.HashFunction) {
		key := stringOfLength(length)
		pairs = append(pairs, measure.Pair(fmt.Sprintf("lookup len %d %s vs %s/%d", length, a, b, size),
			lookupWithHash(a, size, key, fa), lookupWithHash(b, size, key, fb)))
	}
	for _, n := range []int{100, 256} {
		lookup(n, "wide", wide, "par", par)
		lookup(n, "maphash", mh, "par", par)
	}
	for _, n := range []int{8, 20} {
		lookup(n, "maphash", mh, "par", par)
	}
	for _, n := range []int{20, 40} {
		lookup(n, "par", par, "former", hashalt.StringChained)
	}
	pairs = append(pairs,
		structPair("3 uint64", size, words3Key, hashalt.ChainedAsByteArray[words3]),
		structPair("5 uint64", size, words5Key, hashalt.ChainedAsByteArray[words5]),
		structPair("6 float64", size, floats6Key, formerFloats6()),
		measure.Pair(fmt.Sprintf("lookup 3 uint64 direct vs dispatched/%d", size),
			lookupWithHash("direct", size, words3Key, hashalt.Chained24),
			lookupWithHash("dispatched", size, words3Key, hashalt.ChainedAsByteArray[words3])))
	runCapped(t, multiproc.Pairs(pairs...))
}
