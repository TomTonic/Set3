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

// Package threecall is Set3 as users ran it while it hashed through
// hashing.RuntimeHasher.Hash: three calls per hash. It is the baseline for what
// inlining brought; see labHash for why the old library itself cannot be.
//
// set3.go and compact.go are generated; see lab/inlining.
package threecall
