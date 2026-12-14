# ach-masker

Reversible masking of personal data for AI gateways.

Before a request reaches a model, ach-masker replaces values such as a national
ID number, an IBAN, a phone number or an email address with a token. When the
answer comes back, it puts the original values in place of the tokens, so the
model never receives them and the person still reads them.

## Status

Design stage. There is no code yet.

## License

MIT. See [LICENSE](LICENSE).
