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

	"github.com/TomTonic/Set3/lab/measure"
	"github.com/TomTonic/rtcompare/multiproc"
	"github.com/TomTonic/rtcompare/workload"
)

// TestRtcompare_PointerLookup answers how much faster a set of pointers tells
// whether it contains one now that it hashes them inline.
//
// It belongs to phase 2 of the new_hasher plan, which takes the calls out of
// the fixed-size types one after the other. onecall is what the library did for
// pointers before: a call to HashPtr, which is Splitmix64.
//
// It compares the library with onecall for pointers to separately allocated
// objects, and once more for uint32, whose gain at 16 384 elements came out
// differently in two runs (+9.3 and +6.4 %). A positive delta means the library
// is faster.
func TestRtcompare_PointerLookup(t *testing.T) {
	var pairs []multiproc.Pair
	for _, size := range sizes() {
		n := func(w string) string { return fmt.Sprintf("lookup %s prod vs onecall/%d", w, size) }
		pairs = append(pairs,
			measure.Pair(n("pointer"), lookupProd(size, pointerKey), lookupOnecall(size, pointerKey)),
			measure.Pair(n("uint32"), lookupProd(size, uint32Key), lookupOnecall(size, uint32Key)))
	}
	runCapped(t, multiproc.Pairs(pairs...))
}

// TestRtcompare_PointerMutation is the mutating half of
// TestRtcompare_PointerLookup: what the inline hash brings to adding and
// removing pointers.
//
// It belongs to phase 2 of the new_hasher plan and compares the same builds.
//
// It compares the library with onecall at three sizes, each in a steady state
// and for a whole build. A positive delta means the library is faster.
func TestRtcompare_PointerMutation(t *testing.T) {
	var suites []func(*multiproc.Process) error
	var cfg workload.Config
	opt := workloadOptions(cfg)
	for _, size := range sizes() {
		table, err := idTable(size, cfg, pointerKey)
		if err != nil {
			t.Fatal(err)
		}
		suites = append(suites, workload.Suite(fmt.Sprintf("mutate pointer prod vs onecall/%d", size), size,
			prodStructure(size, table), onecallStructure(size, table), opt))
	}
	runCapped(t, multiproc.Suites(suites...))
}
