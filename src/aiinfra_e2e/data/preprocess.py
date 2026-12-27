"""SFT preprocessing helpers for Alpaca-style datasets."""

from __future__ import annotations

from typing import Any, TypedDict, cast

from aiinfra_e2e.data.prompt_format import (
    Message,
    build_messages,
    render_prompt,
)


class SFTRecord(TypedDict):
    messages: list[Message]
    text: str
    input_ids: list[int]
    labels: list[int]


def _tokenize_text(tokenizer: Any, text: str) -> list[int]:
    encoding = tokenizer(text, add_special_tokens=False)
    input_ids = encoding["input_ids"]
    return cast(list[int], input_ids)


def preprocess_record(
    record: dict[str, Any],
    *,
    tokenizer: Any,
    instruction_field: str = "instruction",
    input_field: str = "input",
    output_field: str = "output",
    text_field: str = "text",
) -> SFTRecord:
    """Convert an Alpaca-style row into chat messages, rendered text, and assistant-only labels."""

    instruction = str(record[instruction_field])
    input_value = record.get(input_field)
    output = str(record[output_field])

    input_text = None if input_value in (None, "") else str(input_value)
    messages = build_messages(instruction=instruction, input_text=input_text, output=output)
    text = render_prompt(messages, tokenizer=tokenizer)
    input_ids = _tokenize_text(tokenizer, text)
    # Tokenize the rendered prefix like the full conversation. A tokenizing
    # apply_chat_template call can return a BatchEncoding instead of a list.
    prompt_text = render_prompt(messages[:-1], tokenizer=tokenizer)
    prefix_ids = _tokenize_text(tokenizer, prompt_text)

    labels = [-100] * len(input_ids)
    assistant_start = len(prefix_ids)
    labels[assistant_start:] = input_ids[assistant_start:]

    processed_record: SFTRecord = {
        "messages": messages,
        "text": text,
        "input_ids": input_ids,
        "labels": labels,
    }
    if text_field != "text":
        processed_record[text_field] = text
    return processed_record
