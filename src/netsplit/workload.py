"""Exact token workloads, shared across placement/condition pairs."""
import hashlib
import json
import random


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def make_workload(tokenizer, lengths, seed):
    rows, sources = [], []
    topics = ["orchards", "bridges", "telescope mirrors", "coral reefs",
              "wind turbines", "libraries", "glaciers", "railway signals"]
    for row, length in enumerate(lengths):
        if length < 8:
            raise ValueError("Use at least 8 prompt tokens to preserve distinct prefixes")
        rng = random.Random(seed + row)
        text = f"Request {row}: Explain {topics[row % len(topics)]}. "
        ids = tokenizer.encode(text, add_special_tokens=False)
        while len(ids) < length:
            text += f"Discuss {rng.choice(topics)} with example {rng.randrange(10000)}. "
            ids = tokenizer.encode(text, add_special_tokens=False)
        rows.append(ids[:length])
        sources.append(text)
    if len({tuple(row) for row in rows}) != len(rows):
        raise ValueError("Tokenized batch rows must be distinct")
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    width = max(lengths)
    value = {"seed": seed, "lengths": lengths, "unpadded_token_ids": rows,
             "source_texts_before_token_truncation": sources,
             "input_ids": [[pad] * (width - len(r)) + r for r in rows],
             "attention_mask": [[0] * (width - len(r)) + [1] * len(r) for r in rows],
             "padding": "left", "special_tokens_added": False,
             "eos_policy": "ignore EOS; every row produces exactly output_tokens tokens"}
    value["sha256"] = digest(value)
    return value


def active_at(condition, elapsed_s):
    if condition == "always":
        return True  # Calibration/correctness only.
    duration = {"healthy": 0.0, "brief": 1.0, "sustained": 30.0}[condition]
    return 10.0 <= elapsed_s < 10.0 + duration


def required_decode_seconds(condition):
    return {"healthy": 0.0, "always": 0.0, "brief": 16.0, "sustained": 45.0}[condition]
