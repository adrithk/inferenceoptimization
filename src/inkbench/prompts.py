"""Original prompts. Items 0–2 in each domain are for development only."""

TASKS = {
    "code": [
        "Write a Python function for merging meeting intervals with configurable setup buffers.",
        "Implement a TypeScript undo stack with checkpoints for an image editor.",
        "Create a Rust parser for a status line containing a port, duration and region.",
        "Design a Python generator that emits rolling medians for a temperature sensor.",
        "Write a Go worker pool that preserves input order and supports cancellation.",
        "Build a JavaScript parser for a tiny language of quoted labels and numeric ranges.",
        "Implement a Swift type for a capacity-limited dictionary with stable eviction order.",
        "Write a SQL query that detects users returning after three missed weekly events.",
        "Implement a C string builder for logging with explicit handling of allocation failure.",
        "Write Python tests for a priority queue with aging and deterministic tie breaking.",
        "Implement a Rust iterator for merging sorted time series with missing samples.",
        "Create a TypeScript client that deduplicates concurrent image thumbnail requests.",
        "Build a Python state machine for a vending machine with a refund option.",
        "Write a Go function for a breadth first search with multiple ferry terminals as sources.",
        "Develop a Swift method to coalesce overlapping playback chapters.",
        "Implement a lazy CSV reader for a subset supporting escaped double quotes in Python.",
    ],
    "reasoning": [
        "A bee flies at 3 m/s between two carts approaching at 1 and 2 m/s from 90 m apart. Analyze total flight.",
        "How many necklaces can be made using five ochre and three green beads, counting rotations only?",
        "An orchard sells crates in sizes 9 and 16. Prove the largest impossible positive quantity.",
        "There are 17 players in a round robin with no ties. Prove a lower bound for the best score.",
        "Two fair dice are rolled until their sum is 5 or 10. Derive the odds that 10 appears first.",
        "Find a route visiting each vertex of a cube once and returning to the start. Count the edges used by axis.",
        "Find the shortest common period for lights flashing every 14, 32, and 45 seconds with simultaneous start.",
        "Seven friends each rank four books. Can every book win a head-to-head vote against at least one other?",
        "A courier must visit five stops in a line at positions -7,-2,4,9,17 starting and ending at 3. Minimize distance.",
        "Two different integers from 1 through 17 are picked uniformly. Determine the probability their sum is even.",
        "Calculate the expected number of distinct signs in nine independent draws from five equally likely signs.",
        "Find all integer squares lying strictly between 23 cubed and 24 cubed without brute force.",
        "A bakery makes 14 buns per tray, a cafe needs packs of 9. Find all plans for 60 to 140 buns with no leftovers.",
        "One tower casts a shadow of 23 m and a 1.6 m post casts a 2.2 m shadow. Bound tower height with 5 cm measurement error.",
        "A painter has three colors for a strip of nine tiles. Neighboring tiles must differ. Count symmetric designs.",
        "Find the minimum number of yes/no questions to identify an unknown integer between 1 and 300, and construct a strategy.",
    ],
    "prose": [
        "Explain how a harbor pilot approaches a new port in thick fog.",
        "Write a museum label about an early mechanical calculator.",
        "Describe a rainstorm from inside an abandoned train station.",
        "Explain the difference between a garden and a seed bank to a ten-year-old.",
        "Write a short narrative about two architects sharing a drafting table in winter.",
        "Explain how a community kitchen could measure waste without weighing every ingredient.",
        "Describe why some shadows look sharper than others on a sunny day.",
        "Write an essay on the role of silence in a radio documentary.",
        "Explain why ceramic mugs can feel colder than wooden bowls in the same room.",
        "Draft an oral history interview guide for an island ferry captain.",
        "Write a naturalist journal entry about one square meter of an alpine meadow.",
        "Explain to a new editor how to distinguish a useful detail from a distraction.",
        "Present a proposal for turning a vacant storefront into a tool lending library.",
        "Describe a lighthouse as it might be seen from a passing night train.",
        "Tell the story of a cartographer encountering a newly formed island.",
        "Explain why printing the same photograph on matte and glossy paper changes its appearance.",
    ],
}


def suite(split):
    indices = range(3) if split == "dev" else range(3, 15)
    return [
        (
            f"{c}-{i}",
            c,
            tasks[i]
            + " Include a detailed explanation with examples and edge cases where relevant.",
        )
        for i in indices
        for c, tasks in TASKS.items()
    ]


def prompt_ids(rt, text, ctx):
    if not ctx:
        return rt.encode_prompt(text)
    # Preserve the complete chat wrapper and question. The extra log is a controlled distractor.
    marker = "CONTEXT_MARKER_38842"
    prefix = "Archive log (unrelated background, ignore for the task)\n"
    suffix = "\nEnd archive. Task: " + text
    raw = rt.encode_prompt(prefix + marker + suffix)
    alt = rt.encode_prompt(prefix + "x" + suffix)
    i = 0
    while i < min(len(raw), len(alt)) and raw[i] == alt[i]:
        i += 1
    j = 0
    while j < min(len(raw), len(alt)) - i and raw[-1 - j] == alt[-1 - j]:
        j += 1
    if ctx < i + j or not j:
        raise ValueError("context too short for the chat template and task")
    log = "".join(
        f"Record {k}: station {(k * 13) % 29}, reading {(k * 47 + 19) % 211}, daylight {k % 17} h.\n"
        for k in range(ctx // 10 + 1)
    )
    filler = rt.encode_prompt(log, chat=False)[: ctx - i - j]
    ids = raw[:i] + filler + raw[-j:]
    if len(ids) != ctx:
        raise ValueError("could not construct exact prompt length")
    return ids
