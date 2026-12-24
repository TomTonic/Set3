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

// Package inlining measures what Set3 gains from inlining its hash instead of
// calling it, what is left to gain, and what Set3's hash routines gain over the
// Go runtime's, on identical table code.
//
// The variants are generated copies of the library that differ only in how
// they reach the hash; rtcompare_test.go lists them. TestGeneratedCopiesAreCurrent
// keeps them in step with the library; run it with SET3_INLINING_REGEN=1 after
// changing set3.go or compact.go.
//
// This package is behind the set3lab build tag; see lab/README.md.
package inlining
