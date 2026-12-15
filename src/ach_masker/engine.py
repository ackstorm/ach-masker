"""Replace detected values with tokens, and put the values back."""

import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

TOKEN = re.compile(r"<[A-Z0-9_]+_\d+>")

NOTE = (
    "Texts such as {token} in this conversation stand for real personal data that is kept "
    "from you. The system puts the real value back wherever you write the token: in answers, "
    "files and commands. Write each token exactly as it is, as if it were the value. The "
    "reader sees the values and not the tokens, so do not remark on them or ask for the "
    "real value."
)


@dataclass(frozen=True)
class Detector:
    type: str
    pattern: re.Pattern[str]
    check: Callable[[str], bool] | None = None

    def spans(self, text: str) -> Iterator[tuple[int, int]]:
        for match in self.pattern.finditer(text):
            value = match[0]
            # A greedy pattern can take the word after the value with it:
            # drop trailing words until the check passes.
            while value and self.check and not self.check(value):
                value = value.rpartition(" ")[0]
            if value:
                yield match.start(), match.start() + len(value)


class Session:
    """The tokens of one request: a value gets the same token everywhere in it.

    Tokens are numbered in order of appearance, so masking the same conversation
    again with one more turn gives the same tokens for the turns before it.
    """

    def __init__(self, detectors: Iterable[Detector]) -> None:
        self._detectors = tuple(detectors)
        self.originals: dict[str, str] = {}
        self._tokens: dict[str, str] = {}
        self.counts: dict[str, int] = {}

    def mask(self, text: str) -> str:
        spans = sorted(
            ((start, end, d.type) for d in self._detectors for start, end in d.spans(text)),
            key=lambda span: (span[0], -span[1]),
        )
        out, pos = [], 0
        for start, end, type_ in spans:
            if start < pos:
                continue
            out += text[pos:start], self._token(type_, text[start:end])
            pos = end
        return "".join(out) + text[pos:]

    def _token(self, type_: str, value: str) -> str:
        if value not in self._tokens:
            self.counts[type_] = number = self.counts.get(type_, 0) + 1
            token = f"<{type_}_{number}>"
            self._tokens[value] = token
            self.originals[token] = value
        return self._tokens[value]

    def note(self) -> str:
        """What the model has to be told about the tokens, with the first one as the example."""
        return NOTE.format(token=next(iter(self.originals)))

    def restore(self, text: str, escape: Callable[[str], str] = str) -> str:
        """Put the values back. `escape` adapts a value to where it lands (a JSON string, say)."""
        return TOKEN.sub(
            lambda m: escape(self.originals[m[0]]) if m[0] in self.originals else m[0], text
        )

    def restorer(self, escape: Callable[[str], str] = str) -> "Restorer":
        return Restorer(self, escape)


class Restorer:
    """Restores a text that arrives in chunks, holding back only a token cut by a chunk end."""

    def __init__(self, session: Session, escape: Callable[[str], str] = str) -> None:
        self._session = session
        self._escape = escape
        self._held = ""

    def feed(self, chunk: str) -> str:
        text = self._held + chunk
        self._held = ""
        cut = text.rfind("<")
        if cut >= 0:
            tail = text[cut:]
            # ponytail: scans every token per chunk; a prefix trie if a request holds thousands.
            if any(token.startswith(tail) and token != tail for token in self._session.originals):
                self._held, text = tail, text[:cut]
        return self._session.restore(text, self._escape)

    def flush(self) -> str:
        held, self._held = self._held, ""
        return held


# Requests in flight, by request id. Here and not in an adapter: a host may run an
# adapter's module more than once, and each run must see the same requests.
SESSIONS: dict[str, Session] = {}
