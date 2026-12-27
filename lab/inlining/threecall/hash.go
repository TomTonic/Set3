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

package threecall

import (
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
)

// labHash reproduces the hash call Set3 made while it hashed through
// hashing.RuntimeHasher.Hash, as compiled in a program that imports set3 and
// not hashing, which is every ordinary user: a call to Hash, inside it one to
// Noescape, then the indirect call to the routine.
//
// A test binary that imports hashing itself inlines the first two, which is
// why that Set3 measured faster in the lab than users ever saw it. The noinline
// directives put the calls back.
//
//go:noinline
func labHash[T comparable](seed uint64, fn hashing.HashFunction, k T) uint64 {
	return fn(noescapeCall(unsafe.Pointer(&k)), seed) //nolint:gosec // the laundering hashing.Noescape does
}

// noescapeCall is hashing.Noescape, kept as a call; see labHash.
//
//go:noinline
//go:nosplit
//go:nocheckptr
func noescapeCall(p unsafe.Pointer) unsafe.Pointer {
	x := uintptr(p)
	return unsafe.Pointer(x ^ 0) //nolint:govet,gosec,staticcheck // the pointer laundering is the whole point
}
