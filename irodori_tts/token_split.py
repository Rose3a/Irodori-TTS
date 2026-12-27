"""Split single-token words that Irodori-TTS v5 cannot read as one token, at inference.

The modernbert-ja Unigram vocabulary keeps many long phrases as a single token
("予めご了承", "源泉徴収票", "VSCode"). Some of them were rare in the TTS training data, and
v5 garbles or skips them when it receives them as one token, while it reads them correctly
from the shorter tokens they are made of. With ``RuntimeKey.split_rare_tokens`` the reading
text is tokenized as usual, and every token listed in ``v5_token_splits.tsv`` is then
replaced by the tokens of its listed split. Nothing else changes: the tokens around a listed
word, and every word that is not listed, keep their ordinary ids. The input text itself is
never rewritten.

The list covers only words that were found to be garbled as one token and read correctly once
split. A rare word that v5 reads correctly is not listed, because splitting it can change its
reading or its prosody; for the same reason there is no score threshold over the whole
vocabulary.

Annotation tags are not reading text and keep their ordinary tokens: scoped tags
(``<whisper>``) stay single tokens, and a ``[...]`` description is tokenized as in training.

The list is written for the ``sbintuitions/modernbert-ja-310m`` vocabulary and does not apply
to checkpoints that use another tokenizer.
"""

from __future__ import annotations

from pathlib import Path

from .text_normalization import ANNOTATION_TAG_PATTERN

SPLIT_TOKENIZER_REPO = "sbintuitions/modernbert-ja-310m"
TOKEN_SPLITS_PATH = Path(__file__).with_name("v5_token_splits.tsv")


def load_token_splits(path: Path = TOKEN_SPLITS_PATH) -> dict[str, tuple[str, ...]]:
    """Read ``word<TAB>token|token`` lines: word -> the replacement token(s).

    Entries may split a token into shorter pieces, swap it for a better-trained case variant
    (e.g. ``GOOGLE`` -> ``Google``), or both (e.g. ``SOFTWARE`` -> ``Soft|ware``).
    Further columns, ``#`` lines and blank lines are ignored.
    """
    splits: dict[str, tuple[str, ...]] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        word, _, rest = line.partition("\t")
        tokens = tuple(rest.partition("\t")[0].split("|"))
        joined = "".join(tokens)
        if (
            not word
            or not tokens
            or not all(tokens)
            or len(joined) != len(word)
            or joined.lower() != word.lower()
            or tokens == (word,)
            or word in splits
        ):
            raise ValueError(
                f"{path.name}, line {number}: {word!r} must be listed once, with one or more "
                "replacement tokens separated by '|' that match the word case-insensitively"
            )
        splits[word] = tokens
    return splits


class RareTokenSplitter:
    """Encode text with the listed words split, using a Unigram `tokenizers.Tokenizer`."""

    def __init__(self, backend_tokenizer) -> None:
        from tokenizers import Tokenizer

        # A private copy: the caller's tokenizer keeps its own padding and truncation state.
        self.tokenizer = Tokenizer.from_str(backend_tokenizer.to_str())
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        # Token id of a listed word -> ids of the tokens it is split into.
        self.splits: dict[int, tuple[int, ...]] = {}
        for word, tokens in load_token_splits().items():
            ids = [self.tokenizer.token_to_id(token) for token in (word, *tokens)]
            if None in ids:
                raise ValueError(
                    f"{TOKEN_SPLITS_PATH.name}: {word!r} or one of {tokens} is not a token of "
                    f"{SPLIT_TOKENIZER_REPO}"
                )
            self.splits[ids[0]] = tuple(ids[1:])

    def encode(self, text: str) -> list[int]:
        """Token ids of ``text``; annotation tags keep the ids of the unchanged tokenizer."""
        encoding = self.tokenizer.encode(text, add_special_tokens=False)
        in_tag = [False] * len(text)
        for match in ANNOTATION_TAG_PATTERN.finditer(text):
            in_tag[match.start() : match.end()] = [True] * (match.end() - match.start())
        ids: list[int] = []
        for token_id, (start, end) in zip(encoding.ids, encoding.offsets, strict=True):
            split = self.splits.get(token_id)
            if split is None or any(in_tag[start:end]):
                ids.append(token_id)
            else:
                ids.extend(split)
        return ids
