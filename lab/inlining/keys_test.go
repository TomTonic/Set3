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
