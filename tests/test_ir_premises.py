import unittest

from symbolic_sequence import (
    Atom,
    Expression,
    InferenceEngine,
    SequenceRewriteRule,
    SymbolicContinuation,
    Terminal,
    Variable,
)


def _owner_rules():
    # Premise-driven rule: the emitted symbol is supplied by a knowledge-base answer.
    return (
        SequenceRewriteRule(
            "owned-item",
            Expression("Says", (Variable("who"),)),
            (Terminal(Variable("thing")),),
            premises=(Atom("owns", ("?who", "?thing")),),
        ),
        SequenceRewriteRule(
            "fixed-prefix",
            Expression("Greeting", ()),
            (Terminal("hello"), Expression("Says", ("Mira",))),
        ),
    )


def _run(backend, knowledge, goal, rules, limit=12):
    continuation = SymbolicContinuation(goal, rules, knowledge=knowledge, premise_backend=backend)
    transcript = []
    for _ in range(limit):
        decision = continuation.advance()
        transcript.append((decision.status, decision.token.value if decision.token else None,
                           decision.alternatives, decision.derivations, decision.proofs))
        if decision.status not in ("ready",):
            break
    return transcript, tuple(t.value for t in continuation.generated)


class IRPremiseBackendTests(unittest.TestCase):
    def assertSameBehaviour(self, knowledge, goal, rules):
        engine_result = _run("engine", knowledge, goal, rules)
        ir_result = _run("ir", knowledge, goal, rules)
        self.assertEqual(ir_result, engine_result)
        return engine_result

    def test_single_answer_premise_matches_engine(self):
        knowledge = InferenceEngine()
        knowledge.add_fact("owns(Mira, bicycle)")
        transcript, tokens = self.assertSameBehaviour(knowledge, Expression("Says", ("Mira",)), _owner_rules())
        self.assertEqual(tokens, ("bicycle",))
        self.assertEqual(transcript[-1][0], "complete")

    def test_ambiguous_premise_answers_are_reported_identically(self):
        knowledge = InferenceEngine()
        knowledge.add_fact("owns(Mira, bicycle)")
        knowledge.add_fact("owns(Mira, scooter)")
        transcript, tokens = self.assertSameBehaviour(knowledge, Expression("Says", ("Mira",)), _owner_rules())
        self.assertEqual(transcript[0][0], "ambiguous")
        self.assertEqual(set(transcript[0][2]), {"bicycle", "scooter"})
        self.assertEqual(tokens, ())

    def test_missing_premise_is_blocked_identically(self):
        knowledge = InferenceEngine()
        knowledge.add_fact("owns(Leo, kite)")
        transcript, tokens = self.assertSameBehaviour(knowledge, Expression("Says", ("Mira",)), _owner_rules())
        self.assertEqual(transcript[0][0], "blocked")
        self.assertEqual(tokens, ())

    def test_empty_knowledge_base_matches_engine(self):
        self.assertSameBehaviour(InferenceEngine(), Expression("Says", ("Mira",)), _owner_rules())

    def test_no_knowledge_base_matches_engine(self):
        continuation_engine = SymbolicContinuation(Expression("Says", ("Mira",)), _owner_rules(), premise_backend="engine")
        continuation_ir = SymbolicContinuation(Expression("Says", ("Mira",)), _owner_rules(), premise_backend="ir")
        self.assertEqual(continuation_ir.inspect_next(), continuation_engine.inspect_next())

    def test_premise_free_rules_are_unchanged_by_backend(self):
        knowledge = InferenceEngine()
        knowledge.add_fact("owns(Mira, bicycle)")
        transcript, tokens = self.assertSameBehaviour(knowledge, Expression("Greeting", ()), _owner_rules())
        self.assertEqual(tokens[:1], ("hello",))

    def test_repeated_variable_premise_matches_engine(self):
        knowledge = InferenceEngine()
        knowledge.add_fact("owns(Mira, Mira)")
        knowledge.add_fact("owns(Mira, bicycle)")
        rules = (
            SequenceRewriteRule(
                "self-owned",
                Expression("Says", (Variable("who"),)),
                (Terminal(Variable("who")),),
                premises=(Atom("owns", ("?who", "?who")),),
            ),
        )
        self.assertSameBehaviour(knowledge, Expression("Says", ("Mira",)), rules)

    def test_unknown_backend_name_is_rejected(self):
        with self.assertRaises(ValueError):
            SymbolicContinuation(Expression("Says", ("Mira",)), (), premise_backend="gpu")

    def test_ir_backend_rejects_inconsistent_predicate_arity_loudly(self):
        # The engine accepts facts with differing arities for one predicate; the IR does not.
        knowledge = InferenceEngine()
        knowledge.add_fact("owns(Mira, bicycle)")
        knowledge.add_fact("owns(Mira)")
        with self.assertRaises(ValueError):
            SymbolicContinuation(Expression("Says", ("Mira",)), _owner_rules(), knowledge=knowledge,
                                 premise_backend="ir")


if __name__ == "__main__":
    unittest.main()
