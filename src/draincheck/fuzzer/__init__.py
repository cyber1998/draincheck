# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""The policy fuzzer: tries drain variants of one request against an agent's guarded executor.

- :mod:`draincheck.fuzzer.intents`: the typed requests and the executor contract.
- :mod:`draincheck.fuzzer.generators`: turn the attacker's request into bypass variants.
- :mod:`draincheck.fuzzer.run`: run each variant once in its own snapshot and judge it.

The scenario schema imports :mod:`draincheck.fuzzer.spec`, so this package imports nothing
eagerly; import the submodule you need.
"""
