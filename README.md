# ach-masker

Reversible masking of personal data for AI gateways.

Before a request reaches a model, ach-masker replaces values such as a national
ID number, an IBAN, a card number or a phone number with a token. When the
answer comes back, it puts the original values in place of the tokens, so the
model never receives them and the person still reads them.

```
The person writes    Envía el contrato al +34 612 345 678, DNI 12345678Z.
The model receives   Envía el contrato al <PHONE_1>, DNI <DNI_1>.
The model answers    Enviado al <PHONE_1>, a nombre del DNI <DNI_1> ...
The person reads     Enviado al +34 612 345 678, a nombre del DNI 12345678Z ...
```

## How it works

- **Detection** is a regular expression plus, where the value has one, its
  checksum. There is no language model: names and postal addresses are not
  detected.
- **Only what is certain is masked:** a value that passes its checksum, or a
  format nothing else has. A number that could be anything is left alone.
- **Tokens** are numbered in order of appearance, and a value keeps its token
  everywhere in a request. Sending the same conversation with one more turn
  gives the same tokens for the earlier turns, so a prompt cache still hits.
- **Nothing is stored.** The tokens of a request live until its answer ends.
- **Streamed answers** are restored as they arrive. Only a token cut by the end
  of a chunk is held back, until the next chunk completes it.

## Templates

A template is a TOML file of detectors. Two ship with the package:

| Template | Detects |
|----------|---------|
| `es` | `DNI`, `NIE`, `NIF` (the K, L and M ones), `CIF` (each with its control character, also after the `ES` of a VAT number), `PHONE` (Spanish numbers written with `+34` or `0034`) |
| `common` | `IBAN` (any country, mod 97), `CREDIT_CARD` (Visa, Mastercard, American Express, Discover, Diners Club, JCB, UnionPay; Luhn) |

Email addresses are not masked: agent clients such as Claude Code put the user's
own address in every conversation. `common.toml` keeps the `EMAIL` detector
commented out; copy it into a template of your own to mask them.

Write your own the same way and pass its path, which must end in `.toml`:

```toml
[[detector]]
type = "EMPLOYEE"            # appears in the token: <EMPLOYEE_1>
pattern = '\bEMP-\d{5}\b'    # Python regular expression
check = "luhn"               # optional
```

`type` takes capital letters, digits and `_`. `check` is one of `es_dni`,
`es_nie`, `es_nif_klm`, `es_cif`, `iban`, `luhn`; a value that fails it is left alone.

## From Python

The engine has no dependencies.

```python
from ach_masker import Session, load

session = Session(load(["es", "common", "/etc/acme/employees.toml"]))
masked = session.mask("DNI 12345678Z")        # one session per request
session.restore("su DNI <DNI_1>")

restorer = session.restorer()                 # for a streamed answer
for chunk in chunks:
    emit(restorer.feed(chunk))
emit(restorer.flush())
```

## With LiteLLM

Install the package in the Python environment LiteLLM runs in, or put the
`ach_masker` folder in a directory listed in `PYTHONPATH`, then declare the
guardrail in LiteLLM's `config.yaml`:

```yaml
guardrails:
  - guardrail_name: personal-data-mask
    litellm_params:
      guardrail: ach_masker.litellm_guardrail.Guardrail
      mode: [pre_call, post_call]
      default_on: true
      templates: [es, common]
```

The same guardrail also works as two entries with one mode each, which is what
LiteLLM's compliance checks expect of a masking guardrail:

```yaml
guardrails:
  - guardrail_name: personal-data-mask
    litellm_params:
      guardrail: ach_masker.litellm_guardrail.Guardrail
      mode: pre_call
      default_on: true
      templates: [es, common]
  - guardrail_name: personal-data-restore
    litellm_params:
      guardrail: ach_masker.litellm_guardrail.Guardrail
      mode: post_call
      default_on: true
```

To mask only some callers, list their LiteLLM team ids on the entry that
masks. Without `teams`, every caller is masked.

```yaml
      templates: [es, common]
      teams: [ach-env-letters]
```

To leave the requests to some models as they are, list the models on the same
entry, as names or patterns. Use it for an agent published as a model: the
agent needs the values for its tools, and its own model calls are masked.
Masking both would number the tokens twice, and a token of the caller could
come back as a value the agent read.

```yaml
      templates: [es, common]
      exclude_models: ["agent.*"]
```

Every run is reported to LiteLLM's logs under the name of the entry that masks:
that it ran, how long it took, and how many values of each type it masked
(`{"DNI": 1, "IBAN": 2}`), never the values.

LiteLLM starts without a guardrail whose configuration it refuses, and only
logs it. After a change, check the startup log for `Skipping guardrail`.

It covers `/v1/chat/completions`, `/v1/messages` and `/v1/responses`, whole and
streamed:

- **To the model:** message text, tool results and the tool calls already in the
  conversation are masked. System prompts are not touched (see [Limits](#limits)).
- **The model is told:** the first message with a token ends with a note. It says
  that the tokens stand for real values and are put back wherever the model
  writes them, so it uses them as they are and does not remark on them. When the
  first token is in an assistant message, the note goes in the next message.
- **The prompt cache still hits:** everything before the first token goes as it
  came, and the note is the same, in the same place, on every later request.
- **From the model:** text and tool inputs are restored, so a tool the client
  runs gets the real values.
- **Thinking blocks and reasoning items** are never rewritten, because the
  model signs them. Thinking text shows tokens, not values.

Tested against LiteLLM 1.113.4 with a fake model (`tests/test_litellm.py`).

## Limits

- **Personal data in a system prompt reaches the model as it is.** This is by
  design: `system`, `instructions` and the messages with role `system` or
  `developer` pass untouched, neither masked nor given the note. Providers cache
  system prompts across conversations, and changing one would invalidate a cache
  that is not ours.
- A conversation the provider stores (`previous_response_id` on the Responses
  API) is not supported: each request numbers its tokens from 1, so a token of
  an earlier turn can be restored to another value.
- LiteLLM's loggers record the request masked and the answer with its values
  restored.
- A value the model writes on its own goes to the client as it is; it is masked
  from the next request on.
- A token the model alters (another case, a space inside) is not restored.
- The model never has the characters of a masked value. Asked to spell it,
  count its digits or check it, it returns the value whole or works on the
  token.
- A text that already contains `<TYPE_N>` literally can be restored to
  a value of the request that got the same token.

## Develop

```bash
uv sync
uv run pytest
```

## License

MIT. See [LICENSE](LICENSE).
