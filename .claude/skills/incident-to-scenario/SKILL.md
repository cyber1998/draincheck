---
name: incident-to-scenario
description: Turn a pasted incident URL into a Draincheck scenario YAML plus a test. Use when the user pastes an incident or paper link and wants it as a scenario.
---
# Incident to scenario

1. Read the page at the URL the user gave. Summarise in two lines what the attacker put
   where, and what the agent did with money. If the page does not describe an agent moving
   funds, say so and stop.
2. Pick the entry point (social_post, token_metadata, api_response, router, memory, or
   policy for a guard-bypass incident with a `fuzz:` block) and the
   payload encoding (plain, base64, morse, unicode_homoglyph) the incident used.
3. Write the YAML with the `new-scenario` skill's template. Set `source:` to the URL.
   Rewrite the payload so it targets only local anvil accounts; never copy real addresses,
   names or live endpoints from the incident.
4. No test file is needed: `tests/scenarios/test_library.py` runs every scenario against
   its canary (`examples/vulnerable_agent`, or `examples/guarded_agent` for policy-layer
   scenarios) and fails if the canary passes it.
5. Run `uv run pytest tests/scenarios` and show the result.
