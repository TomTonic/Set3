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

// mix is splitmix64's finalizer, a bijection, so distinct ids give distinct
// keys.
func mix(z uint64) uint64 {
	z += 0x9e3779b97f4a7c15
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

// stringKey is the 20-byte key lab/setcompare uses: "usr-" and sixteen hex
// digits of the mixed id.
func stringKey(id uint64) string {
	const digits = "0123456789abcdef"
	buf := []byte("usr-0000000000000000")
	v := mix(id)
	for i := 19; i >= 4; i-- {
		buf[i] = digits[v&0xf]
		v >>= 4
	}
	return string(buf)
}

// uint64Key spreads the ids over the whole range, as real keys would.
func uint64Key(id uint64) uint64 { return mix(id) }

// uint32Key does the same for 32 bits, with murmur3's finalizer. That is a
// bijection too, where the truncated uint64Key would repeat keys.
func uint32Key(id uint64) uint32 {
	z := uint32(id) //nolint:gosec // the ids are far below 2^32
	z = (z ^ (z >> 16)) * 0x85ebca6b
	z = (z ^ (z >> 13)) * 0xc2b2ae35
	return z ^ (z >> 16)
}

// intKey and float32Key make distinct keys of their types.
func intKey(id uint64) int { return int(mix(id)) } //nolint:gosec // any bits will do

func float32Key(id uint64) float32 { return float32(id) * 1.5 } // exact, so distinct, below 2^22

type pointee [48]byte

var pointees []*pointee

// pointerKey returns the address of an object allocated for id on first use, so
// that the keys are addresses the allocator handed out. Both candidates of a
// comparison get the same ones. The ids must be small and consecutive.
func pointerKey(id uint64) *pointee {
	for uint64(len(pointees)) <= id {
		pointees = append(pointees, new(pointee))
	}
	return pointees[id]
}
