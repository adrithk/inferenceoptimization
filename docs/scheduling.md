# How much room is there for a better scheduler?

For a fixed drafter, an oversized tree wastes target work. An undersized one repeats shared reads. The experiment below tests the size of that opportunity before changing the live policy.

## Protocol

- Work on the development split with the pinned default DSpark drafter, exact verification, greedy output, 32-token prefill chunks and no suffix copying. The action set is the first 1–8 positions of the upstream probability ranking, including the current token. Width one still pays for a proposal. Compare with pure serial decoding separately.
- Build a serial reference once per prompt. At every prefix, draft a forest from that history. Check its largest candidate block, record the router decisions for all 48 visits, commit just the root and proceed one token. Project the smaller ancestor-closed subtrees out of that block. Check greedy decisions against the reference and compare projected decisions with rounds that actually ran.
- Measure round durations on separate streams with balanced randomized widths, normal cache commits and no routing hooks. Preserve flags for power, thermal state and paging. Treat all these timings as diagnostics. Match each timed action to its prefix and proposed subtree before using any expert counts.
- Fit costs on other prompts. Compare width and shape alone, counts of distinct experts, and the number of four-assignment work units. Compare estimates available at decision time against those using completed routing. Real future routes and accepted lengths belong only in offline analysis.
- For each response, use dynamic programming to minimize total predicted time through the last token. Every edge costs a whole round and advances by the number of tokens that its proposal would actually commit. Compare with fixed widths and upstream selection under the same cap. Boundaries, canonical drafter state, omitted suffix copies and fitted costs make this a **conditional** bound. A projected ratio is never a measured speedup.

## Decision rules

If hindsight improves on the strongest fixed or capped upstream policy by less than 5% across prompts, deprioritize scheduling for this action set. If observed expert counts help but a predictor using only pre-verification features fails to improve cost estimates on other prompts, keep expert counts offline. Advance a policy to paired development measurements only when its signal transfers. Reserve held-out prompts for a finalist with exact IDs and a credible gain over the strongest compatible baseline. The overall goal remains a 25% sustained gain on AC.
