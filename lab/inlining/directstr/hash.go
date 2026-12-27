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

// Package directstr is Set3 with its string hash called directly instead of
// through a function value.
//
// hashing.HashString costs 143 and is not inlinable wherever it is called
// from, so for strings "direct" means a static call in place of the indirect
// one: the most any dispatch scheme could achieve for this type. set3.go and
// compact.go are copied here unchanged except for the hash call; the copies are
// generated and kept current by lab/inlining's TestGeneratedCopiesAreCurrent.
//
// Only string elements are hashed correctly: labHash reads every element as a
// string.
package directstr

import (
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
)

// labHash calls the string routine by name. noescape is the one copied along
// with set3.go.
func labHash[T comparable](seed uint64, _ hashing.HashFunction, k T) uint64 {
	return hashing.HashString(noescape(unsafe.Pointer(&k)), seed) //nolint:gosec
}
