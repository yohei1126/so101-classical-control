# Agent fixtures (Issue #54)

Committed, deterministic fixtures for the offline LLM skill loop. They are tiny
synthetic drawings and scripted JSON responses, not robot images or model
output.

- `scenarios.json` — scripted `StubLLM` responses for each scenario: success
  first try, failure then a successful retry, failure then failure, malformed
  LLM output, malformed judge output, and gate rejection (joint limit and
  workspace). Each `preview_override` names a deliberate gate violation.
- `frames/` — three small solid-color PNGs (each well under 20 kB) standing in
  for `top_cam` (sponge off/on the paper) and `wrist_cam`.

The frames were drawn with Pillow from a fixed script (constant shapes and
colors, no randomness) and committed as PNG. The tests load them with Pillow and
never regenerate them.
