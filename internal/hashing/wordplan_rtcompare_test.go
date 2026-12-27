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

// This is lab code — it carries the set3lab tag and is compiled out of an
// ordinary build, like everything under lab/. It lives here rather than under
// lab/ because it measures buildWordClosure against buildClosureFromOps, and
// both are package-internal. The alternative was a hand-written replica of the
// chain in lab/hashalt, which would have been a baseline nobody could check
// against what the generator actually emits. It measures through lab/measure
// like every other lab comparison; nothing in the default build sees that
// import.
//
// Run it with:
//
//	go test -tags set3lab -run TestRtcompare_WordPathVsChain -v ./internal/hashing
package hashing

import (
	"fmt"
	"reflect"
	"testing"
	"unsafe"

	"github.com/TomTonic/Set3/lab/measure"
	"github.com/TomTonic/rtcompare"
	"github.com/TomTonic/rtcompare/multiproc"
)

var rtWordSink uint64

// rtWordValues is how many distinct values of a shape each candidate cycles
// through: enough that the hashed data is not one cache line the branch
// predictor has memorised, few enough to stay in L1 for the largest shape.
const rtWordValues = 256

// rtWordShapes are the type shapes the comparison covers. Each must take the
// word path, which wordPathCandidate checks.
func rtWordShapes() []struct {
	name string
	typ  reflect.Type
} {
	f64 := reflect.TypeOf(float64(0))
	f32 := reflect.TypeOf(float32(0))
	return []struct {
		name string
		typ  reflect.Type
	}{
		{"2xfloat64", reflect.ArrayOf(2, f64)},
		{"3xfloat64", reflect.ArrayOf(3, f64)},
		{"4xfloat64", reflect.ArrayOf(4, f64)},
		{"6xfloat64", reflect.ArrayOf(6, f64)},
		{"8xfloat64", reflect.ArrayOf(8, f64)},
		{"3xfloat32", reflect.ArrayOf(3, f32)},
		{"4xfloat32", reflect.ArrayOf(4, f32)},
		{"6xfloat32", reflect.ArrayOf(6, f32)},
		{"8xfloat32", reflect.ArrayOf(8, f32)},
		{"2xcomplex128", reflect.TypeOf(wpComplex2{})},
		{"int64x2+float64", reflect.TypeOf(wpBlock16Float{})},
		{"2xfloat64+string", reflect.TypeOf(wpFloatString{})},
	}
}

// wordPathCandidate builds one of the two closures the generator can build for
// ty — the word closure when words is true, the seed-threading chain otherwise
// — together with its own rtWordValues distinct values of ty, and returns a
// candidate that hashes them in turn. The closure is called through the
// HashFunction value, exactly as Set3 calls it.
func wordPathCandidate(t *testing.T, ty reflect.Type, words bool) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		ops := mergeByteBlocks(flattenTypeOps(ty, 0))
		fn, name := buildWordClosure(ops), "words"
		if fn == nil {
			t.Fatalf("%s does not take the word path; the comparison would be chain against chain", ty)
		}
		if !words {
			fn, name = buildClosureFromOps(ops), "chain"
		}

		values := reflect.New(reflect.ArrayOf(rtWordValues, ty)).Elem()
		for i := range rtWordValues {
			fillForHashing(values.Index(i), i)
		}
		base, size := values.Addr().UnsafePointer(), ty.Size()
		const seed = uint64(0x243f6a8885a308d3)

		return rtcompare.Candidate{Name: name, Batch: func(n uint64) {
			var acc uint64
			for i := range n {
				acc ^= fn(unsafe.Add(base, uintptr(i%rtWordValues)*size), seed)
			}
			rtWordSink ^= acc
		}}
	}
}

// fillForHashing puts finite values into every field that differ from one
// salt to the next, so that every value of a candidate's table is distinct.
func fillForHashing(v reflect.Value, salt int) {
	switch v.Kind() {
	case reflect.Float32, reflect.Float64:
		v.SetFloat(1.5 + float64(salt))
	case reflect.Complex64, reflect.Complex128:
		v.SetComplex(complex(1.5+float64(salt), -2.5))
	case reflect.String:
		v.SetString(fmt.Sprintf("vienna%04d", salt))
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		v.SetInt(int64(11 + salt%100))
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		v.SetUint(uint64(11 + salt%100))
	case reflect.Array:
		for i := range v.Len() {
			fillForHashing(v.Index(i), salt*v.Len()+i)
		}
	case reflect.Struct:
		for i := range v.NumField() {
			fillForHashing(v.Field(i), salt*v.NumField()+i)
		}
	}
}

// TestRtcompare_WordPathVsChain answers how much faster a struct key holding
// floats hashes since the generator mixes its fields as words instead of
// threading each field's hash into the next as a seed.
//
// It belongs to the hash generator in package hashing, which builds one of the
// two closures for every struct or array element type that holds floats. Both
// are built here for the same types and compared with rtcompare across
// processes through lab/measure.
//
// For every shape, both closures hash the same 256 distinct values in the same
// order; a positive delta means the word path is faster. It asserts nothing
// about who wins, only that every shape takes the word path.
func TestRtcompare_WordPathVsChain(t *testing.T) {
	var pairs []multiproc.Pair
	for _, shape := range rtWordShapes() {
		pairs = append(pairs, measure.Pair(shape.name+" words vs chain",
			wordPathCandidate(t, shape.typ, true), wordPathCandidate(t, shape.typ, false)))
	}
	measure.Run(t, pairs...)
}
