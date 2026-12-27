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
)

// stringOfLength makes key functions for strings of exactly n >= 8 bytes: base
// 36 digits of the id, which keep 8 bytes distinct, repeated and varied.
func stringOfLength(n int) func(uint64) string {
	return func(id uint64) string {
		const digits = "0123456789abcdefghijklmnopqrstuvwxyz"
		buf, v := make([]byte, n), id
		for i := range buf {
			if i%8 == 0 {
				v = id + uint64(i) //nolint:gosec
			}
			buf[i] = digits[v%36]
			v /= 36
		}
		return string(buf)
	}
}

// mixedString makes strings of 8 to 40 bytes in no predictable order, so that
// the processor cannot guess the branches on the length.
func mixedString(id uint64) string { return stringOfLength(8 + int(mix(id)%33))(id) } //nolint:gosec

// lookupWithHash is lookupProd for a set that hashes with fn.
func lookupWithHash[T comparable](name string, size int, key func(uint64) T, fn hashing.HashFunction) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		d := makeLookupData(size, key)
		s := set3.EmptyWithCapacityAndHashFunction[T](uint32(size), fn) //nolint:gosec
		for _, k := range d.members {
			s.Add(k)
		}
		j := 0
		return rtcompare.Candidate{Name: name, Batch: func(n uint64) {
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

// TestRtcompare_StringCandidates answers which string hash makes looking up
// strings in a set fastest.
//
// It belongs to phase 3 of the new_hasher plan. The candidates are in
// lab/hashalt; "now" is StringChained, the library's hash until StringPar
// replaced it, and "runtime" the hash of Go's own maps. All run in the library's set through the same indirect call.
//
// runtime hashes with AES instructions, so par against it also tells what an AES
// hash of our own in assembly could gain, most of all at 100 bytes. Built
// with GOEXPERIMENT=simd on arm64, simd joins in: it uses Go's SIMD package,
// which as of Go 1.27 has carry-less multiplication there but no AES.
//
// For strings of 8, 20, 40 and 100 bytes and of mixed lengths, in a set of 1024,
// it compares par with now and with runtime, and simd with par. par is flat up to
// 16 bytes, where flat stands in for it. A positive delta means the first-named hash is faster.
func TestRtcompare_StringCandidates(t *testing.T) {
	const size = 1024
	var pairs []multiproc.Pair
	for _, k := range []struct {
		name string
		key  func(uint64) string
	}{{"len 8", stringOfLength(8)}, {"len 20", stringOfLength(20)}, {"len 40", stringOfLength(40)}, {"len 100", stringOfLength(100)}, {"mixed", mixedString}} {
		now := lookupWithHash("now", size, k.key, hashalt.StringChained)
		flat := lookupWithHash("flat", size, k.key, hashalt.StringFlat)
		par := lookupWithHash("par", size, k.key, hashalt.StringPar)
		goHash := lookupWithHash("runtime", size, k.key, RuntimeHasher[string]())
		n := func(w string) string { return fmt.Sprintf("lookup %s %s/%d", k.name, w, size) }
		pairs = append(pairs, measure.Pair(n("par vs runtime"), par, goHash))
		if k.name == "len 8" {
			pairs = append(pairs, measure.Pair(n("flat vs now"), flat, now))
		}
		if simd := hashalt.SIMDString(); simd != nil && k.name != "len 8" {
			pairs = append(pairs, measure.Pair(n("simd vs par"), lookupWithHash("simd", size, k.key, simd), par))
		}
		if k.name != "len 8" {
			pairs = append(pairs, measure.Pair(n("par vs now"), par, now))
		}
	}
	runCapped(t, multiproc.Pairs(pairs...))
}
