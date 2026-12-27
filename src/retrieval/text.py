"""Deterministic English words and Chinese character/bigram tokenization."""

import re
import unicodedata


def tokens(text: str) -> list:
    result = []
    for item in re.findall(
        r"[a-z0-9_]+|[\u3400-\u9fff]+", unicodedata.normalize("NFC", text).lower()
    ):
        if re.fullmatch(r"[\u3400-\u9fff]+", item):
            result.extend(item)
            result.extend(item[i : i + 2] for i in range(len(item) - 1))
        else:
            result.append(item)
    return result


def industrial_tokens(text):
    text = unicodedata.normalize("NFKC", text).lower()
    return tokens(text) + re.findall(r"[a-z0-9]+(?:[-./_:][a-z0-9]+)+", text)
