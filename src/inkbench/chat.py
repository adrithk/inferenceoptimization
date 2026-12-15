"""Resident interactive inference. Conversation state stays in this process."""

import sys

from .display import Answer


def fit(history, question, encode, budget):
    """Drop whole turns when extending the prompt would exceed budget."""
    user = {"role": "user", "content": question}
    for start in range(0, len(history) + 1, 2):
        messages = [*history[start:], user]
        ids = encode(messages)
        if len(ids) <= budget:
            return messages, ids, start // 2
    raise ValueError("Current message exceeds the input budget")


def chat(engine, args, profile):
    from runtime_mlx.runtime import encode_messages

    def encode(messages):
        return encode_messages(engine.rt.tokenizer, messages)

    history = []
    print("Inkling ready. /clear resets history. /quit exits.", file=sys.stderr)
    while True:
        try:
            question = input("You › " if sys.stdin.isatty() else "").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question in ("/quit", "/exit"):
            break
        if question == "/clear":
            history.clear()
            print("History cleared.", file=sys.stderr)
            continue
        try:
            messages, ids, removed = fit(
                history, question, encode, args.history_tokens - 2 * args.direct
            )
        except ValueError as exc:
            print(exc, file=sys.stderr)
            continue
        if removed:
            print(
                f"Removed {removed} older turn(s) to fit the input budget.",
                file=sys.stderr,
            )
        try:
            row = engine.run(
                ids,
                args.mode,
                n=args.tokens,
                profile=profile,
                echo=True,
                direct=args.direct,
            )
        except KeyboardInterrupt:
            print("\nTurn discarded.", file=sys.stderr)
            continue
        answer = Answer(args.direct).select(row["ids"])
        if answer:
            text = engine.rt.tokenizer.decode(answer, skip_special_tokens=True)
            history = [*messages, dict(role="assistant", content=text)]
        else:
            print(
                "No answer text. Try a higher token cap or --direct.", file=sys.stderr
            )
        extra = [*row["issues"]]
        if row["stop"] == "limit":
            extra.append("token limit reached")
        print(
            f"{row['tps']:.2f} tok/s · TTFT {row['ttft_s']:.2f}s · {row['context']} input tokens"
            + (" · " + ", ".join(extra) if extra else ""),
            file=sys.stderr,
        )
