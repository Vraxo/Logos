import json
import unittest

from symbolic_sequence import Atom, Expression, SequenceRewriteRule, Terminal, Variable
from symbolic_sequence.ir_rules import (
    REPLACEMENT_EXPRESSION,
    REPLACEMENT_LITERAL,
    REPLACEMENT_VARIABLE,
    RuleTable,
    encode_rules,
)
from symbolic_sequence.ir_terms import TermEncodingError


def _statement_rules():
    subject, relation, object_value = Variable("subject"), Variable("relation"), Variable("object")
    return (
        SequenceRewriteRule(
            "statement-construction",
            Expression("Statement", (subject, relation, object_value)),
            (
                Terminal("<assistant>"),
                Expression("Entity", (subject,)),
                Expression("Relation", (relation,)),
                Expression("Entity", (object_value,)),
                Terminal("</turn>"),
            ),
        ),
        SequenceRewriteRule(
            "entity-surface",
            Expression("Entity", (Variable("entity"),)),
            (Terminal(Variable("entity")),),
        ),
    )


def _premise_rules():
    return (
        SequenceRewriteRule(
            "owned-item",
            Expression("Says", (Variable("who"),)),
            (Terminal(Variable("thing")),),
            premises=(Atom("owns", ("?who", "?thing")), Atom("color", ("?thing", "blue"))),
        ),
        SequenceRewriteRule(
            "fixed-prefix",
            Expression("Greeting", ()),
            (Terminal("hello"), Expression("Says", ("Mira",))),
        ),
    )


class RuleRoundTripTests(unittest.TestCase):
    def test_rules_decode_to_equal_values(self):
        for rules in (_statement_rules(), _premise_rules()):
            table = encode_rules(rules)
            self.assertEqual(table.decode_rules(), rules)

    def test_json_round_trip_preserves_tables_and_rules(self):
        rules = _statement_rules() + _premise_rules()
        table = encode_rules(rules)
        restored = RuleTable.from_dict(json.loads(json.dumps(table.to_dict())))
        self.assertEqual(restored, table)
        self.assertEqual(restored.decode_rules(), rules)

    def test_replacement_kinds_are_recorded_per_symbol(self):
        table = encode_rules(_statement_rules()[:1])
        self.assertEqual(table.replacement_kinds, (
            REPLACEMENT_LITERAL, REPLACEMENT_EXPRESSION, REPLACEMENT_EXPRESSION,
            REPLACEMENT_EXPRESSION, REPLACEMENT_LITERAL,
        ))
        table = encode_rules(_statement_rules()[1:])
        self.assertEqual(table.replacement_kinds, (REPLACEMENT_VARIABLE,))

    def test_premise_variables_round_trip_through_question_mark_syntax(self):
        decoded = encode_rules(_premise_rules()).decode_rules()[0]
        self.assertEqual(decoded.premises[0], Atom("owns", ("?who", "?thing")))
        self.assertEqual(decoded.premises[1], Atom("color", ("?thing", "blue")))

    def test_empty_rule_set_round_trips(self):
        table = encode_rules(())
        self.assertEqual(table.decode_rules(), ())

    def test_rejects_non_rule_values(self):
        with self.assertRaises(TypeError):
            encode_rules(["not a rule"])


class RuleValidationTests(unittest.TestCase):
    def setUp(self):
        self.table = encode_rules(_premise_rules())
        self.data = self.table.to_dict()

    def _with(self, **changes):
        data = dict(self.data)
        data.update(changes)
        return data

    def test_rejects_pattern_that_is_not_an_expression(self):
        patterns = list(self.data["patterns"])
        patterns[0] = 0  # Node 0 is a leaf in this table.
        with self.assertRaises(TermEncodingError):
            RuleTable.from_dict(self._with(patterns=patterns))

    def test_rejects_replacement_kind_mismatch(self):
        kinds = list(self.data["replacement_kinds"])
        kinds[0] = REPLACEMENT_EXPRESSION  # The first replacement is a variable terminal, not an expression.
        with self.assertRaises(TermEncodingError):
            RuleTable.from_dict(self._with(replacement_kinds=kinds))

    def test_rejects_unknown_replacement_kind(self):
        kinds = list(self.data["replacement_kinds"])
        kinds[0] = 7
        with self.assertRaises(TermEncodingError):
            RuleTable.from_dict(self._with(replacement_kinds=kinds))

    def test_rejects_bad_premise_offsets(self):
        with self.assertRaises(TermEncodingError):
            RuleTable.from_dict(self._with(premise_offsets=[0, 99, 99]))

    def test_rejects_blank_rule_name(self):
        with self.assertRaises(TermEncodingError):
            RuleTable.from_dict(self._with(names=["   ", self.data["names"][1]]))


if __name__ == "__main__":
    unittest.main()
