# Recognize french personal-history questions

The opt-in selective route recognizes French personal-history questions such as “Quand avons-nous choisi ce nom ?”. General knowledge and arithmetic questions do not trigger this route solely because they contain “quand” or “combien”.

See [configuration](../README.md#configuration) and the regression cases in [the test suite](../tests/test_selective_session_bundle.py).
