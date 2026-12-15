import json
import random
from pathlib import Path

import pytest

from ach_masker import Session, load
from ach_masker.engine import TOKEN

LETTER = "Redacta la carta para el DNI 12345678Z, cuenta ES91 2100 0418 4502 0005 1332."
MASKED = "Redacta la carta para el DNI <DNI_1>, cuenta <IBAN_1>."


def session() -> Session:
    return Session(load(["es", "common"]))


def test_mask_then_restore_gives_the_original_back():
    s = session()
    assert s.mask(LETTER) == MASKED
    assert s.restore(f"Carta: {MASKED}") == f"Carta: {LETTER}"


def test_same_value_keeps_its_token_across_texts():
    s = session()
    s.mask("ana@example.com y 12345678Z")
    assert s.mask("otra vez 12345678Z y luis@example.com") == (
        "otra vez <DNI_1> y <EMAIL_2>"
    )


def test_tokens_do_not_depend_on_a_later_turn():
    turn1 = ["hola ana@example.com", "tu DNI es 12345678Z"]
    first, second = session(), session()
    masked1 = [first.mask(t) for t in turn1]
    masked2 = [second.mask(t) for t in [*turn1, "y luis@example.com"]]
    assert masked2[:2] == masked1


@pytest.mark.parametrize(
    "text",
    [
        "DNI 12345678A",  # wrong control letter
        "cuenta ES91 2100 0418 4502 0005 1333",  # wrong IBAN check digits
        "tarjeta 4111 1111 1111 1112",  # fails Luhn
        "timestamp 1765432109876",  # 13 digits, not a card
        "CIF A58818502",
        "CIF A5881850A",  # a company of type A takes a digit
        "CIF Q28260008",  # a body of type Q takes a letter
        "tel 612 345 678",  # no country prefix: any nine digits would match
        "pedido 612345678",
    ],
)
def test_value_failing_its_check_is_left_alone(text):
    assert session().mask(text) == text


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("NIE X1234567L", "NIE <NIE_1>"),
        ("CIF A58818501", "CIF <CIF_1>"),
        ("CIF Q2826000H", "CIF <CIF_1>"),
        ("CIF G58818501 y G5881850A", "CIF <CIF_1> y <CIF_2>"),  # type G takes either
        ("CIF A0081850J", "CIF <CIF_1>"),  # non-resident (00): either
        ("tel +34 612 345 678.", "tel <PHONE_1>."),
        ("tel 0034612345678", "tel <PHONE_1>"),
        ("tarjeta 4111 1111 1111 1111", "tarjeta <CREDIT_CARD_1>"),
        ("IBAN ES9121000418450200051332 BIC CAIXESBB", "IBAN <IBAN_1> BIC CAIXESBB"),
        ("IBAN ES91 2100 0418 4502 0005 1332 BIC CAIXESBB", "IBAN <IBAN_1> BIC CAIXESBB"),
        ("IBAN DE89 3704 0044 0532 0130 00 ok", "IBAN <IBAN_1> ok"),
    ],
)
def test_shipped_detectors(text, masked):
    assert session().mask(text) == masked


def test_restore_leaves_an_unknown_token_alone():
    assert session().restore("<DNI_9>") == "<DNI_9>"


def test_streamed_restore_equals_whole_restore_for_any_chunking():
    s = session()
    masked = s.mask(LETTER) + " <b>bold</b> <DNI_1 <DNI_9> a < b"
    whole = s.restore(masked)
    rng = random.Random(0)
    for _ in range(500):
        restorer, out, i = s.restorer(), "", 0
        while i < len(masked):
            n = rng.randint(1, 7)
            out += restorer.feed(masked[i : i + n])
            i += n
        assert out + restorer.flush() == whole


def test_stream_holds_back_only_a_cut_token():
    s = session()
    s.mask(LETTER)
    restorer = s.restorer()
    assert restorer.feed("a < b, <i>hola</i> <DN") == "a < b, <i>hola</i> "
    assert restorer.feed("I_1> fin") == "12345678Z fin"


def test_restore_can_escape_values_for_json():
    s = Session(load([str(Path(__file__).with_name("quote.toml"))]))
    masked = s.mask('nota "secreta" aqui')
    payload = json.dumps({"text": masked})
    escape = lambda v: json.dumps(v)[1:-1]  # noqa: E731
    assert json.loads(s.restore(payload, escape)) == {"text": 'nota "secreta" aqui'}


def test_user_template_file(tmp_path):
    template = tmp_path / "acme.toml"
    template.write_text("[[detector]]\ntype = 'EMPLOYEE'\npattern = '\\bEMP-\\d{5}\\b'\n")
    s = Session(load(["es", str(template)]))
    assert s.mask("EMP-00042 con DNI 12345678Z") == "<EMPLOYEE_1> con DNI <DNI_1>"


@pytest.mark.parametrize(
    "body",
    [
        "[[detector]]\ntype = 'bad type'\npattern = 'x'\n",
        "[[detector]]\ntype = 'X'\npattern = 'x'\ncheck = 'nope'\n",
    ],
)
def test_bad_user_template_is_refused(tmp_path, body):
    template = tmp_path / "bad.toml"
    template.write_text(body)
    with pytest.raises(ValueError):
        load([str(template)])


def test_the_note_for_the_model_gives_the_first_token_as_its_example():
    s = session()
    masked = s.mask(LETTER)
    assert TOKEN.findall(s.note()) == TOKEN.findall(masked)[:1]
