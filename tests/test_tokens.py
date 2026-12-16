import unittest

from symbolic_sequence.tokens import Token, render, tokenize, tokenize_text


class TokenTests(unittest.TestCase):
    def test_general_sequence_tokenizer_preserves_whitespace_tokens(self):
        values = tuple(token.value for token in tokenize("1.4kg bicycle?"))

        self.assertEqual(("1.4kg", "bicycle?"), values)

    def test_language_tokenizer_separates_terminal_punctuation(self):
        values = tuple(
            token.value
            for token in tokenize_text("The cat sat on the mat.")
        )

        self.assertEqual(
            ("The", "cat", "sat", "on", "the", "mat", "."),
            values,
        )

    def test_language_tokenizer_preserves_protocol_markers(self):
        values = tuple(
            token.value
            for token in tokenize_text("<assistant> the cat sat.")
        )

        self.assertEqual(
            ("<assistant>", "the", "cat", "sat", "."),
            values,
        )

    def test_renderer_attaches_punctuation_without_changing_tokens(self):
        tokens = tokenize_text("Hello, world!")

        self.assertEqual(("Hello", ",", "world", "!"), tuple(token.value for token in tokens))
        self.assertEqual("Hello, world!", render(tokens))

    def test_renderer_keeps_opening_punctuation_attached_to_following_text(self):
        tokens = tokenize_text("(the cat).")

        self.assertEqual("(the cat).", render(tokens))


if __name__ == "__main__":
    unittest.main()
