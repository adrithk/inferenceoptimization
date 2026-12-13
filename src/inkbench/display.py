"""Text presentation for the pinned Inkling chat format."""

# Correspond to message_model, content_text and end_message in tokenizer_config.json.
MODEL, TEXT, END = 200001, 200004, 200010
FIRST_SPECIAL = 199998


def answer_prefix(ids):
    if not ids or ids[-1] != END:
        raise ValueError("--direct requires a complete Inkling chat prompt")
    return [*ids, MODEL, TEXT]


class Answer:
    """Select answer IDs across arbitrary speculative chunks before detokenizing."""

    def __init__(self, direct=False):
        self.model = direct
        self.visible = direct
        self.count = 0

    def select(self, chunk):
        result = []
        for token in chunk:
            if token == MODEL:
                self.model = True
                self.visible = False
            elif token == TEXT:
                self.visible = self.model
            elif token >= FIRST_SPECIAL:
                self.visible = False
                if token in (END, 200000, 200002, 200003, 200006):
                    self.model = False
            elif self.visible:
                result.append(token)
        self.count += len(result)
        return result


def stop_reason(ids, eos, limit):
    if ids and ids[-1] in eos:
        return "eos"
    return "limit" if len(ids) >= limit else "stream ended"
