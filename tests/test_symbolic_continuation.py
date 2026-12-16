import unittest

from symbolic_sequence import (
    Atom,
    InferenceEngine,
    Expression,
    SequenceRewriteRule,
    SymbolicContinuation,
    Terminal,
    TokenStream,
    Variable,
)


def statement_rules():
    subject = Variable("subject")
    relation = Variable("relation")
    object_value = Variable("object")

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
        SequenceRewriteRule(
            "relation-surface",
            Expression("Relation", (Variable("relation"),)),
            (Terminal(Variable("relation")),),
        ),
    )


class SymbolicContinuationTests(unittest.TestCase):
    def generate_all(self, continuation):
        generated = []
        while True:
            decision = continuation.advance()
            if decision.status == "complete":
                break
            self.assertEqual("ready", decision.status)
            self.assertIsNotNone(decision.token)
            generated.append(decision.token.value)
        return tuple(generated)

    def test_composes_a_new_symbolic_combination_one_token_at_a_time(self):
        continuation = SymbolicContinuation(
            Expression("Statement", ("Mira", "owns", "bicycle")),
            statement_rules(),
        )

        self.assertEqual(
            (
                "<assistant>",
                "Mira",
                "owns",
                "bicycle",
                "</turn>",
            ),
            self.generate_all(continuation),
        )
        self.assertTrue(continuation.is_complete)

    def test_same_rules_realize_new_entities_without_new_handlers(self):
        rules = statement_rules()
        continuation = SymbolicContinuation(
            Expression("Statement", ("Leo", "owns", "telescope")),
            rules,
        )

        self.assertEqual(
            (
                "<assistant>",
                "Leo",
                "owns",
                "telescope",
                "</turn>",
            ),
            self.generate_all(continuation),
        )

    def test_logical_premises_determine_the_emitted_answer(self):
        knowledge = InferenceEngine()
        knowledge.add_fact("owns(Mira,bicycle)")
        knowledge.add_fact("owns(Leo,telescope)")

        owner = Variable("owner")
        object_value = Variable("object")
        rules = (
            SequenceRewriteRule(
                "answer-who-owns",
                Expression("WhoOwns", (object_value,)),
                (
                    Expression("Statement", (owner, "owns", object_value)),
                ),
                premises=(Atom("owns", ("?owner", "?object")),),
            ),
            *statement_rules(),
        )
        continuation = SymbolicContinuation(
            Expression("WhoOwns", ("bicycle",)),
            rules,
            knowledge=knowledge,
        )

        first = continuation.inspect_next()
        self.assertEqual("ready", first.status)
        self.assertTrue(
            any(
                "owner='Mira'" in step and "owns(Mira, bicycle)" in step
                for proof in first.proofs
                for step in proof
            )
        )

        self.assertEqual(
            (
                "<assistant>",
                "Mira",
                "owns",
                "bicycle",
                "</turn>",
            ),
            self.generate_all(continuation),
        )

    def test_multiple_logical_answers_are_not_arbitrarily_selected(self):
        knowledge = InferenceEngine()
        knowledge.add_fact("owns(Mira,bicycle)")
        knowledge.add_fact("owns(Leo,bicycle)")

        owner = Variable("owner")
        object_value = Variable("object")
        rules = (
            SequenceRewriteRule(
                "answer-who-owns",
                Expression("WhoOwns", (object_value,)),
                (Expression("Statement", (owner, "owns", object_value)),),
                premises=(Atom("owns", ("?owner", "?object")),),
            ),
            *statement_rules(),
        )
        continuation = SymbolicContinuation(
            Expression("WhoOwns", ("bicycle",)),
            rules,
            knowledge=knowledge,
        )

        first = continuation.advance()
        self.assertEqual("ready", first.status)
        self.assertEqual("<assistant>", first.token.value)

        second = continuation.inspect_next()
        self.assertEqual("ambiguous", second.status)
        self.assertCountEqual(("Mira", "Leo"), second.alternatives)
        self.assertEqual(("<assistant>",), tuple(token.value for token in continuation.generated))

    def test_missing_logical_fact_blocks_the_continuation(self):
        knowledge = InferenceEngine()
        owner = Variable("owner")
        object_value = Variable("object")
        rule = SequenceRewriteRule(
            "answer-who-owns",
            Expression("WhoOwns", (object_value,)),
            (Terminal(Variable("owner")),),
            premises=(Atom("owns", ("?owner", "?object")),),
        )
        continuation = SymbolicContinuation(
            Expression("WhoOwns", ("bicycle",)),
            (rule,),
            knowledge=knowledge,
        )

        self.assertEqual("blocked", continuation.inspect_next().status)
        self.assertEqual((), continuation.generated)

    def test_generated_symbols_append_to_the_same_conversation_stream(self):
        stream = TokenStream()
        stream.append_turn("user", "Who owns the bicycle?")
        continuation = SymbolicContinuation(
            Expression("Statement", ("Mira", "owns", "bicycle")),
            statement_rules(),
            stream=stream,
        )

        original_stream = stream.values()
        prediction = continuation.predict_next_token()
        self.assertEqual("ready", prediction.status)
        self.assertEqual("<assistant>", prediction.token.value)
        self.assertEqual(original_stream, stream.values())

        while True:
            decision = continuation.advance()
            if decision.status == "complete":
                break
            self.assertEqual("ready", decision.status)

        self.assertEqual(
            (
                "<user>", "Who", "owns", "the", "bicycle?", "</turn>",
                "<assistant>", "Mira", "owns", "bicycle", "</turn>",
            ),
            stream.values(),
        )

    def test_multiple_valid_first_symbols_are_reported_as_ambiguous(self):
        goal = Expression("Greeting")
        rules = (
            SequenceRewriteRule("greeting-hi", goal, (Terminal("Hi"),)),
            SequenceRewriteRule("greeting-hello", goal, (Terminal("Hello"),)),
        )
        stream = TokenStream()
        stream.append_turn("user", "Say hello.")
        continuation = SymbolicContinuation(goal, rules, stream=stream)
        original_stream = stream.values()

        decision = continuation.predict_next_token()

        self.assertEqual("ambiguous", decision.status)
        self.assertEqual(original_stream, stream.values())
        self.assertCountEqual(("Hi", "Hello"), decision.alternatives)
        self.assertEqual(2, decision.derivations)
        self.assertEqual((), continuation.generated)
        self.assertEqual("ambiguous", continuation.advance().status)
        self.assertEqual((), continuation.generated)

    def test_shared_prefix_is_emitted_before_a_later_ambiguity(self):
        goal = Expression("Answer")
        rules = (
            SequenceRewriteRule(
                "answer-owns",
                goal,
                (Terminal("Mira"), Expression("OwnsAnswer")),
            ),
            SequenceRewriteRule(
                "answer-likes",
                goal,
                (Terminal("Mira"), Expression("LikesAnswer")),
            ),
            SequenceRewriteRule(
                "owns-answer",
                Expression("OwnsAnswer"),
                (Terminal("owns"),),
            ),
            SequenceRewriteRule(
                "likes-answer",
                Expression("LikesAnswer"),
                (Terminal("likes"),),
            ),
        )
        continuation = SymbolicContinuation(goal, rules)

        first = continuation.advance()
        self.assertEqual("ready", first.status)
        self.assertEqual("Mira", first.token.value)

        second = continuation.inspect_next()
        self.assertEqual("ambiguous", second.status)
        self.assertCountEqual(("owns", "likes"), second.alternatives)
        self.assertEqual(("Mira",), tuple(token.value for token in continuation.generated))

    def test_unknown_expression_has_no_justified_continuation(self):
        continuation = SymbolicContinuation(Expression("Unknown"), ())

        self.assertEqual("blocked", continuation.inspect_next().status)
        self.assertEqual("blocked", continuation.advance().status)
        self.assertEqual((), continuation.generated)

    def test_recursive_rule_cycle_is_blocked_instead_of_looping(self):
        goal = Expression("Loop")
        rule = SequenceRewriteRule("loop-again", goal, (goal,))
        continuation = SymbolicContinuation(goal, (rule,))

        self.assertEqual("blocked", continuation.inspect_next().status)
        self.assertEqual((), continuation.generated)

    def test_expansion_limit_does_not_emit_an_unproven_symbol(self):
        first = Expression("First")
        second = Expression("Second")
        third = Expression("Third")
        rules = (
            SequenceRewriteRule("first-to-second", first, (second,)),
            SequenceRewriteRule("second-to-third", second, (third,)),
            SequenceRewriteRule("third-to-token", third, (Terminal("done"),)),
        )
        continuation = SymbolicContinuation(
            first,
            rules,
            maximum_depth=2,
        )

        self.assertEqual("limit", continuation.inspect_next().status)
        self.assertEqual((), continuation.generated)

    def test_repeated_variables_must_unify_to_the_same_value(self):
        value = Variable("value")
        goal = Expression("SamePair", (value, value))
        rule = SequenceRewriteRule("same-pair", goal, (Terminal("same"),))

        mismatch = SymbolicContinuation(
            Expression("SamePair", ("Mira", "Leo")),
            (rule,),
        )
        match = SymbolicContinuation(
            Expression("SamePair", ("Mira", "Mira")),
            (rule,),
        )

        self.assertEqual("blocked", mismatch.inspect_next().status)
        self.assertEqual("ready", match.inspect_next().status)
        self.assertEqual("same", match.advance().token.value)


if __name__ == "__main__":
    unittest.main()
