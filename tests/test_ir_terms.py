import json
import unittest

from symbolic_sequence import Expression, Variable
from symbolic_sequence.ir_terms import (
    KIND_EXPRESSION,
    KIND_STRING,
    KIND_VARIABLE,
    TermEncodingError,
    TermTable,
    encode_terms,
)


def _statement_pattern():
    return Expression("Statement", (Variable("subject"), Variable("relation"), Variable("object")))


def _nested_term():
    return Expression("Statement", (
        "Mira",
        Expression("Relation", (Variable("relation"),)),
        Expression("Entity", (Expression("Box", ("crate",)),)),
    ))


class TermRoundTripTests(unittest.TestCase):
    def test_nested_terms_decode_to_equal_values(self):
        for term in (_statement_pattern(), _nested_term(), "plain", Variable("x")):
            table, (root,) = encode_terms([term])
            self.assertEqual(table.decode(root), term)

    def test_json_round_trip_preserves_table_exactly(self):
        table, roots = encode_terms([_statement_pattern(), _nested_term()])
        restored = TermTable.from_dict(json.loads(json.dumps(table.to_dict())))
        self.assertEqual(restored, table)
        self.assertEqual([restored.decode(r) for r in roots], [_statement_pattern(), _nested_term()])

    def test_identical_subterms_share_one_node(self):
        shared = Expression("Entity", (Variable("entity"),))
        table, (a, b) = encode_terms([shared, Expression("Pair", (shared, shared))])
        self.assertEqual(table.decode(b).arguments, (shared, shared))
        self.assertEqual(sum(1 for k in table.kinds if k == KIND_EXPRESSION), 2)

    def test_same_text_as_constant_and_variable_stays_distinct(self):
        table, (constant, variable) = encode_terms(["x", Variable("x")])
        self.assertEqual(table.kinds[constant], KIND_STRING)
        self.assertEqual(table.kinds[variable], KIND_VARIABLE)
        self.assertEqual(table.decode(constant), "x")
        self.assertEqual(table.decode(variable), Variable("x"))

    def test_constants_may_contain_spaces_and_punctuation(self):
        table, (root,) = encode_terms([Expression("Says", ("red blue", "."))])
        self.assertEqual(table.decode(root), Expression("Says", ("red blue", ".")))

    def test_rejects_wrong_argument_type(self):
        with self.assertRaises(TypeError):
            encode_terms([42])


class TermValidationTests(unittest.TestCase):
    def setUp(self):
        self.table, (self.root,) = encode_terms([_nested_term()])
        self.data = self.table.to_dict()

    def _with(self, **changes):
        data = dict(self.data)
        data.update(changes)
        return data

    def test_rejects_forward_or_self_reference(self):
        args = list(self.data["args"])
        args[0] = len(self.data["kinds"]) - 1  # Points at the root or later.
        with self.assertRaises(TermEncodingError):
            TermTable.from_dict(self._with(args=args))

    def test_rejects_arguments_on_leaf_nodes(self):
        leaf = self.data["kinds"].index(KIND_STRING)
        offsets = list(self.data["arg_offsets"])
        # Give the leaf a single argument by shifting later offsets.
        args = list(self.data["args"])
        args.insert(offsets[leaf], 0)
        offsets = [o if i <= leaf else o + 1 for i, o in enumerate(offsets)]
        with self.assertRaises(TermEncodingError):
            TermTable.from_dict(self._with(args=args, arg_offsets=offsets))

    def test_rejects_unknown_kind(self):
        kinds = list(self.data["kinds"])
        kinds[0] = 9
        with self.assertRaises(TermEncodingError):
            TermTable.from_dict(self._with(kinds=kinds))

    def test_rejects_variable_name_with_whitespace(self):
        names = list(self.data["names"])
        names[names.index("relation")] = "bad name"
        with self.assertRaises(TermEncodingError):
            TermTable.from_dict(self._with(names=names))

    def test_rejects_bad_offsets(self):
        with self.assertRaises(TermEncodingError):
            TermTable.from_dict(self._with(arg_offsets=[1] + self.data["arg_offsets"][1:]))

    def test_rejects_non_integer_fields_and_booleans(self):
        with self.assertRaises(TermEncodingError):
            TermTable.from_dict(self._with(text=[True] + self.data["text"][1:]))
        with self.assertRaises(TermEncodingError):
            TermTable.from_dict({k: v for k, v in self.data.items() if k != "kinds"})


if __name__ == "__main__":
    unittest.main()
