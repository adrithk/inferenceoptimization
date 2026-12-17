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

## First M5 replay

The [collector](../src/inkbench/frontier.py) ran on the 8-core M5 Air with the default drafter. The [log](../evidence/m5/frontier.jsonl) and [report](../evidence/m5/frontier.json) contain **diagnostic data**. Power was battery throughout. All nine serial and mixed-width streams had pageouts and swapins above the timing gate. The machine reached fair thermal state during the second prompt. None of the ratios below measure a deployed speedup.

Three 128-token serial responses gave 381 prefixes after prefill. The first eight possible widths, restricted by the remaining output budget, gave 2,964 actions. The collector verified one maximal tree per prefix and renumbered the smaller subtrees by ancestry. In a separate pair of mixed-width streams per prompt, every output token matched serial. Of 318 timed rounds, 306 matched their projected tokens and parent layout. Every aligned action had the predicted acceptance length. The other 12 proposed different subtrees and were excluded from pricing. This is one reason a path through canonical one-row histories can differ from a real run.

| Development prompt | Aligned / total rounds | Best fixed or capped policy | Hindsight gain over that policy | Shape policy vs that policy |
| --- | ---: | --- | ---: | ---: |
| Code | 96 / 102 | Capped upstream | +21.0% | −4.7% |
| Reasoning | 91 / 91 | Width four | +27.1% | +6.0% |
| Prose | 119 / 125 | Capped upstream | +18.8% | +4.9% |
| Geometric mean | 306 / 318 | Best for each prompt | **+22.2%** | **+1.9%** |

For each prompt the [analysis](../src/inkbench/frontier_analysis.py) fits a robust linear model to the other two prompts. Durations are in units of each prompt's serial decode time per token to account for machine speed. Converting a prediction back to milliseconds uses that prompt's measured serial rate. All policies in the table pay the same fitted costs, including the proposal. That model uses the observed number of four-assignment work units. Only the hindsight policy knows future acceptance. The shape policy maximizes expected advancement from drafter probabilities divided by estimated cost from width, branching and depth. Width four here means the four highest-ranked positions, which can include siblings. It differs from fixed linear drafting.

### Can we use routing before verification?

| Available features | Mean absolute round-time error across 306 aligned observations |
| --- | ---: |
| Width, branching, depth | 4.18 ms |
| Above plus confidence and repeated proposal tokens | 4.23 ms |
| Shape plus distinct experts after verification | 3.33 ms |
| Shape plus work units after verification | 3.20 ms |

The cheap features lowered work-unit prediction error from 54.9 to 51.9 units per block. They did not improve latency estimates. Under identical work-unit prices, adding even perfect route counts to the probability-based selector changed its modeled gain over capped upstream from 4.1% to 5.0%. Most of the gap to the oracle depends on knowing **which tokens will match**. A runtime route predictor has little support here. The evidence favors reducing verification cost and studying acceptance prediction.

The cap excludes wide suffix copies and larger adaptive trees. The three prompts share the same length cap, and their early responses can be easier to draft than later text. These ratios do not compare a live implementation to the unrestricted exact decoder. They also do not establish whether the 25% sustained target is achievable.

## Reproduce

For an interactive view, open [the offline report](../evidence/index.html) and select **Scheduler**. The slider includes prefixes a real run might skip after a long acceptance. **Next difference** finds a disagreement between the shape policy and the hindsight choice. The displayed whole-response rates use capped upstream as a common reference. The table above uses each prompt's best reference, which differs on reasoning.

Use a new output path for a fresh capture on Metal. Scoring the checked-in log uses CPU only and does not load the model.

```sh
./inkling frontier --suite dev --tokens 128 --limit 3 --reps 2 --out runs/frontier.jsonl
./inkling frontier --input evidence/m5/frontier.jsonl
```

## Marginal acceptance experiment

The probability assigned to a drafted node estimates the chance that its token appears on the accepted path. Adding one ranked node can increase the number of committed tokens by zero or one. This gives us binary labels from the existing grid, including positions a particular policy would skip.

Compare four rules in a fixed two-by-two experiment. Keep the unmodified probabilities or recalibrate them by logistic regression using the original log odds, node rank and whether the maximum depth increased. Keep the ordinary expected-tokens-per-time decision or select the block maximizing expected tokens minus a time charge. Fit the charge on the two training prompts by iterating the ratio of summed predicted tokens to summed predicted costs across all prefixes. A fixed draft cost cancels from the marginal comparison. This approximation assumes that the value of future time is independent of the current choice.

Evaluate each whole policy on the third prompt using the same offline work-unit prices as above. Score probability calibration separately using mean squared probability error (Brier score). Use no future expert counts or acceptance labels in live choices. To justify a new standalone mode from these data, look for a geometric mean gain of at least 5% over each prompt's strongest comparison policy and no loss on any prompt. Otherwise retain these rules as diagnostics. These prompts have already informed other analyses. Even a pass requires independent live development tests.

### Results on 2,583 added nodes

| Probability estimate | Decision | Code | Reasoning | Prose | Geometric mean |
| --- | --- | ---: | ---: | ---: | ---: |
| Raw | Ratio | −4.7% | +6.0% | +4.9% | +1.9% |
| Raw | Time charge | −2.6% | +5.8% | +3.5% | **+2.2%** |
| Recalibrated | Ratio | −3.7% | +1.0% | +5.9% | +1.0% |
| Recalibrated | Time charge | −2.2% | +1.0% | +4.2% | +1.0% |

These are modeled differences from the best comparison policy for each prompt. The first row reproduces the original shape policy. Recalibration reduced the pooled Brier score from 0.1202 to 0.1188, but neither rule made better choices overall with the calibrated probabilities. All four missed the predeclared threshold. The live decoder remains unchanged by this experiment.

The [replay](../src/inkbench/marginal.py) fits each calibration with a unit L2 penalty centered on the raw log odds. It freezes the decisions before scoring the path of visited prefixes. The [aggregate results](../evidence/m5/marginal.json) include each fold's fitted coefficients, charge, width counts and comparison policy. Reproduce them on CPU with the project environment.

```sh
PYTHONPATH=src .venv/bin/python -m inkbench.marginal evidence/m5/frontier.jsonl
```
