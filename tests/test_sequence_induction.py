import unittest

from symbolic_sequence import RawSequenceContinuation


class RawSequenceContinuationTests(unittest.TestCase):
    def setUp(self):
        self.continuation = RawSequenceContinuation()

    def test_continues_a_repeated_symbolic_cycle_from_raw_text(self):
        result = self.continuation.continue_text("red blue red blue red")

        self.assertEqual("proposed", result.status)
        self.assertEqual("blue", result.next_symbol)
        self.assertEqual(("repeating-block",), tuple(item.family for item in result.hypotheses))

    def test_continues_a_three_symbol_cycle(self):
        result = self.continuation.continue_text("A B C A B C A B")

        self.assertEqual("proposed", result.status)
        self.assertEqual("C", result.next_symbol)

    def test_two_complete_cycles_are_enough_to_form_a_repeat_hypothesis(self):
        result = self.continuation.continue_text("red blue red blue")

        self.assertEqual("proposed", result.status)
        self.assertEqual("red", result.next_symbol)

    def test_continues_a_constant_difference_integer_sequence(self):
        result = self.continuation.continue_text("1 2 3")

        self.assertEqual("proposed", result.status)
        self.assertEqual("4", result.next_symbol)
        self.assertEqual("constant-difference", result.hypotheses[0].family)

    def test_continues_a_decreasing_integer_sequence(self):
        result = self.continuation.continue_text("9 6 3")

        self.assertEqual("proposed", result.status)
        self.assertEqual("0", result.next_symbol)

    def test_continues_signed_integer_sequence(self):
        result = self.continuation.continue_text("-3 -1 1")

        self.assertEqual("proposed", result.status)
        self.assertEqual("3", result.next_symbol)

    def test_accepts_comma_separated_integer_prefixes(self):
        result = self.continuation.continue_text("1, 2, 3")

        self.assertEqual("proposed", result.status)
        self.assertEqual("4", result.next_symbol)

    def test_does_not_invent_a_linguistic_continuation(self):
        result = self.continuation.continue_text("the cat sat on the")

        self.assertEqual("underdetermined", result.status)
        self.assertIsNone(result.next_symbol)
        self.assertEqual((), result.hypotheses)

    def test_does_not_infer_a_cycle_from_only_one_occurrence(self):
        result = self.continuation.continue_text("red blue green")

        self.assertEqual("underdetermined", result.status)
        self.assertIsNone(result.next_symbol)

    def test_two_symbols_are_insufficient_for_arithmetic_induction(self):
        result = self.continuation.continue_text("1 2")

        self.assertEqual("underdetermined", result.status)
        self.assertIsNone(result.next_symbol)

    def test_empty_prefix_is_underdetermined(self):
        result = self.continuation.continue_text("")

        self.assertEqual("underdetermined", result.status)
        self.assertIsNone(result.next_symbol)

    def test_rejects_non_text_input(self):
        with self.assertRaises(TypeError):
            self.continuation.continue_text(("1", "2", "3"))


if __name__ == "__main__":
    unittest.main()
