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

// TestRtcompare_FloatLookup answers how much faster a set of floats tells
// whether it contains a value now that it hashes them inline, and whether sets
// of integers pay for it.
//
// It belongs to phase 2 of the new_hasher plan, which takes the calls out of
// the fixed-size types one after the other. onecall is what the library did for
// floats at first. The integers kept their instructions but have the code for
// floats next to them, which only onecall's fixed distance can show: compare
// their deltas with those of TestRtcompare_HalfWordLookup in the commit message
// of a56db11 (uint32 +9.1, +9.3 and +7.4 %, int +13.2, +12.9 and +13.0 %).
//
// It compares the library with onecall for both floats and both integers at
// three sizes. A positive delta means the library is faster.
func TestRtcompare_FloatLookup(t *testing.T) {
	var pairs []multiproc.Pair
	for _, size := range sizes() {
		n := func(w string) string { return fmt.Sprintf("lookup %s prod vs onecall/%d", w, size) }
		pairs = append(pairs,
			measure.Pair(n("float64"), lookupProd(size, floatKey), lookupOnecall(size, floatKey)),
			measure.Pair(n("float32"), lookupProd(size, float32Key), lookupOnecall(size, float32Key)),
			measure.Pair(n("int"), lookupProd(size, intKey), lookupOnecall(size, intKey)),
			measure.Pair(n("uint32"), lookupProd(size, uint32Key), lookupOnecall(size, uint32Key)))
	}
	runCapped(t, multiproc.Pairs(pairs...))
}

// TestRtcompare_FloatMutation is the mutating half of
// TestRtcompare_FloatLookup: what the inline hash brings to adding and removing
// floats.
//
// It belongs to phase 2 of the new_hasher plan and compares the same builds.
//
// It compares the library with onecall for both floats at three sizes, each in
// a steady state and for a whole build. A positive delta means the library is
// faster.
func TestRtcompare_FloatMutation(t *testing.T) {
	var suites []func(*multiproc.Process) error
	var cfg workload.Config
	opt := workloadOptions(cfg)
	for _, size := range sizes() {
		n := func(w string) string { return fmt.Sprintf("mutate %s prod vs onecall/%d", w, size) }
		t64, err := keyTable(size, cfg, floatKey)
		if err != nil {
			t.Fatal(err)
		}
		t32, err := keyTable(size, cfg, float32Key)
		if err != nil {
			t.Fatal(err)
		}
		suites = append(suites,
			workload.Suite(n("float64"), size, prodStructure(size, t64), onecallStructure(size, t64), opt),
			workload.Suite(n("float32"), size, prodStructure(size, t32), onecallStructure(size, t32), opt))
	}
	runCapped(t, multiproc.Suites(suites...))
}
