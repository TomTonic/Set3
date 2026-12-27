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
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
)

// abiMapType mirrors the head of internal/abi.MapType in Go 1.27 on a 64-bit
// platform: the 48-byte abi.Type, three type pointers, then the key hasher.
// TestRuntimeHasherIsTheMapHasher fails if the layout ever moves.
type abiMapType struct {
	_                [48]byte
	key, elem, group unsafe.Pointer
	hasher           func(unsafe.Pointer, uintptr) uintptr
}

// RuntimeHasher returns the function map[T]struct{} hashes its keys with, as
// a hashing.HashFunction.
//
// Returns the hasher the compiler generated for T: for uint64 the chain into
// the runtime's AES routine, for string strhash. There is no error case, but
// the result is only meaningful while abiMapType matches the running Go
// release, which TestRuntimeHasherIsTheMapHasher checks.
//
// It is the reference the inlining experiment measures Set3's own routines
// against. Placed in a set with set3.EmptyWithCapacityAndHashFunction, it is
// reached through exactly the call structure the production routine is, so a
// comparison between the two measures the hash bodies and nothing else. This
// is how the dolthub hasher Set3 once depended on read the same field; here it
// is a measuring instrument behind the set3lab tag, not a dependency.
func RuntimeHasher[T comparable]() hashing.HashFunction {
	var m map[T]struct{}
	var e any = m
	typ := (*[2]unsafe.Pointer)(unsafe.Pointer(&e))[0] //nolint:gosec // reads the eface type word
	h := (*abiMapType)(typ).hasher
	return *(*hashing.HashFunction)(unsafe.Pointer(&h)) //nolint:gosec // identical signature on 64-bit platforms
}
