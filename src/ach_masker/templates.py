"""Templates: TOML files of detectors, the ones shipped here and the user's own."""

import re
import tomllib
from collections.abc import Callable, Iterable
from pathlib import Path

from .engine import Detector

_SHIPPED = Path(__file__).parent / "templates"
_TYPE = re.compile(r"[A-Z0-9_]+")
_DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"


def _compact(value: str) -> str:
    return re.sub(r"[\s.-]", "", value).upper()


def _es_dni(value: str) -> bool:
    v = _compact(value)
    return v[-1] == _DNI_LETTERS[int(v[:-1]) % 23]


def _es_nie(value: str) -> bool:
    v = _compact(value)
    return _es_dni(str("XYZ".index(v[0])) + v[1:])


def _es_nif_klm(value: str) -> bool:
    return _es_dni(_compact(value)[1:])


def _es_cif(value: str) -> bool:
    v = _compact(value)
    digits = [int(c) for c in v[1:8]]
    total = sum(digits[1::2]) + sum(sum(divmod(2 * d, 10)) for d in digits[0::2])
    control = (10 - total % 10) % 10
    digit, letter = str(control), "JABCDEFGHI"[control]
    # The entity type fixes the kind of control character; a non-resident (00) takes either.
    if v[1:3] != "00":
        if v[0] in "ABEH":
            return v[8] == digit
        if v[0] in "PQRSW":
            return v[8] == letter
    return v[8] in (digit, letter)


def _iban(value: str) -> bool:
    v = _compact(value)
    return 15 <= len(v) <= 34 and int("".join(str(int(c, 36)) for c in v[4:] + v[:4])) % 97 == 1


def _luhn(value: str) -> bool:
    digits = [int(c) for c in value if c.isdigit()]
    doubled = sum(sum(divmod(2 * d, 10)) for d in digits[-2::-2])
    return (sum(digits[-1::-2]) + doubled) % 10 == 0


CHECKS: dict[str, Callable[[str], bool]] = {
    "es_dni": _es_dni,
    "es_nie": _es_nie,
    "es_nif_klm": _es_nif_klm,
    "es_cif": _es_cif,
    "iban": _iban,
    "luhn": _luhn,
}


def load(templates: Iterable[str]) -> list[Detector]:
    """A name ending in `.toml` is a file; any other names a template shipped here."""
    detectors = []
    for name in templates:
        path = Path(name) if name.endswith(".toml") else _SHIPPED / f"{name}.toml"
        for entry in tomllib.loads(path.read_text())["detector"]:
            check = entry.get("check")
            if not _TYPE.fullmatch(entry["type"]):
                raise ValueError(f"{path}: type {entry['type']!r} must match {_TYPE.pattern}")
            if check is not None and check not in CHECKS:
                raise ValueError(f"{path}: unknown check {check!r}; one of {sorted(CHECKS)}")
            detectors.append(
                Detector(entry["type"], re.compile(entry["pattern"]), CHECKS[check] if check else None)
            )
    return detectors
