import unittest
from symbolic_sequence import Atom, InferenceEngine, SymbolicState, TokenStream, tokenize

class InferenceEngineTests(unittest.TestCase):
    def setUp(self): self.engine = InferenceEngine()

    def test_unifies_query_variables_with_facts(self):
        self.engine.add_fact("owns(Mira, bicycle)")
        self.engine.add_fact("owns(Mira, scooter)")
        self.assertEqual(self.engine.query("owns(Mira, ?thing)"), ({"?thing":"bicycle"},{"?thing":"scooter"}))

    def test_rule_derives_new_relation(self):
        self.engine.add_fact("parent(Mira, Leo)")
        self.engine.add_fact("parent(Leo, Ada)")
        self.engine.add_rule("grandparent(?x, ?z) <- parent(?x, ?y), parent(?y, ?z)")
        self.assertEqual(self.engine.query("grandparent(Mira, ?grandchild)"), ({"?grandchild":"Ada"},))

    def test_same_rule_generalizes_to_other_entities(self):
        for fact in ("parent(Mira, Leo)","parent(Leo, Ada)","parent(Nia, Omar)","parent(Omar, Ivo)"): self.engine.add_fact(fact)
        self.engine.add_rule("grandparent(?x, ?z) <- parent(?x, ?y), parent(?y, ?z)")
        self.assertEqual(self.engine.query("grandparent(Mira, ?who)"), ({"?who":"Ada"},))
        self.assertEqual(self.engine.query("grandparent(Nia, ?who)"), ({"?who":"Ivo"},))

    def test_rule_variables_are_standardized_apart(self):
        for fact in ("edge(A, B)","edge(B, C)","edge(X, Y)"): self.engine.add_fact(fact)
        self.engine.add_rule("path(?a, ?b) <- edge(?a, ?b)")
        self.assertEqual(self.engine.query("path(?from, ?to)"), ({"?from":"A","?to":"B"},{"?from":"B","?to":"C"},{"?from":"X","?to":"Y"}))

    def test_multiple_rules_contribute_answers(self):
        self.engine.add_fact("parent(Mira, Leo)")
        self.engine.add_fact("guardian(Mira, Ada)")
        self.engine.add_rule("related(?x, ?y) <- parent(?x, ?y)")
        self.engine.add_rule("related(?x, ?y) <- guardian(?x, ?y)")
        self.assertEqual(self.engine.query("related(Mira, ?who)"), ({"?who":"Leo"},{"?who":"Ada"}))

    def test_retraction_changes_future_inference(self):
        self.engine.add_fact("parent(Mira, Leo)")
        self.engine.add_fact("parent(Leo, Ada)")
        self.engine.add_rule("grandparent(?x, ?z) <- parent(?x, ?y), parent(?y, ?z)")
        self.assertEqual(len(self.engine.query("grandparent(Mira, ?who)")), 1)
        self.engine.retract_fact("parent(Leo, Ada)")
        self.assertEqual(self.engine.query("grandparent(Mira, ?who)"), ())

    def test_unknown_query_has_no_answers(self):
        self.engine.add_fact("owns(Mira, bicycle)")
        self.assertEqual(self.engine.query("owns(Leo, ?thing)"), ())

    def test_duplicate_facts_and_rules_are_ignored(self):
        self.assertTrue(self.engine.add_fact("parent(Mira, Leo)"))
        self.assertFalse(self.engine.add_fact("parent(Mira, Leo)"))
        rule="ancestor(?x, ?y) <- parent(?x, ?y)"
        self.assertTrue(self.engine.add_rule(rule))
        self.assertFalse(self.engine.add_rule(rule))

    def test_rejects_unbound_head_variables(self):
        with self.assertRaises(ValueError): self.engine.add_rule("orphan(?x) <- parent(Mira, Leo)")

    def test_rejects_variables_in_stored_facts(self):
        with self.assertRaises(ValueError): self.engine.add_fact("parent(?x, Leo)")

    def test_recursive_rules_terminate_on_cycles(self):
        self.engine.add_fact("edge(A, B)")
        self.engine.add_fact("edge(B, A)")
        self.engine.add_rule("reach(?x, ?y) <- edge(?x, ?y)")
        self.engine.add_rule("reach(?x, ?z) <- edge(?x, ?y), reach(?y, ?z)")
        self.assertEqual(self.engine.query("reach(A, ?where)"), ({"?where":"B"},{"?where":"A"}))

    def test_shared_token_stream(self):
        stream=TokenStream()
        engine=InferenceEngine(stream)
        engine.append_user_turn("+ parent(Mira, Leo)")
        engine.append_assistant_turn("Fact added.")
        self.assertEqual(stream.values(), ("<user>","+","parent(Mira,","Leo)","</turn>","<assistant>","Fact","added.","</turn>"))

    def test_typed_atoms_preserve_multiword_values(self):
        self.engine.add_fact_atom(Atom("color", ("box", "dark red")))

        self.assertEqual(
            ({"?value": "dark red"},),
            self.engine.query_atom(Atom("color", ("box", "?value"))),
        )

    def test_question_mark_punctuation_is_a_literal_fact_term(self):
        self.assertTrue(self.engine.add_fact_atom(Atom("punctuation", ("?",))))
        self.assertEqual(({"?mark": "?"},), self.engine.query_atom(Atom("punctuation", ("?mark",))))
        self.assertEqual(({},), self.engine.query_atom(Atom("punctuation", ("?",))))

    def test_only_identifier_shaped_question_terms_are_variables(self):
        self.assertTrue(self.engine.add_fact_atom(Atom("symbol", ("?!",))))
        self.assertEqual(({},), self.engine.query_atom(Atom("symbol", ("?!",))))
        self.assertEqual(({"?value": "?!"},), self.engine.query_atom(Atom("symbol", ("?value",))))

    def test_typed_atoms_can_be_retracted(self):
        fact = Atom("color", ("box", "dark red"))
        self.engine.add_fact_atom(fact)

        self.assertTrue(self.engine.retract_fact_atom(fact))
        self.assertFalse(self.engine.retract_fact_atom(fact))
        self.assertEqual((), self.engine.query_atom(Atom("color", ("box", "?value"))))

    def test_predicate_fact_index_tracks_additions_and_retractions(self):
        first = Atom("color", ("box", "dark red"))
        second = Atom("color", ("wall", "blue"))
        unrelated = Atom("shape", ("box", "square"))

        self.engine.add_fact_atom(first)
        self.engine.add_fact_atom(second)
        self.engine.add_fact_atom(unrelated)

        self.assertEqual(
            (
                {"?subject": "box", "?value": "dark red"},
                {"?subject": "wall", "?value": "blue"},
            ),
            self.engine.query_atom(Atom("color", ("?subject", "?value"))),
        )
        self.assertTrue(self.engine.retract_fact_atom(first))
        self.assertEqual(
            ({"?subject": "wall", "?value": "blue"},),
            self.engine.query_atom(Atom("color", ("?subject", "?value"))),
        )
        self.assertEqual(2, len(self.engine.facts()))
        self.assertTrue(self.engine.add_fact_atom(first))
        self.assertEqual(3, len(self.engine.facts()))

    def test_typed_atoms_still_apply_general_inference_rules(self):
        self.engine.add_fact_atom(Atom("parent", ("Mira", "Leo")))
        self.engine.add_fact_atom(Atom("parent", ("Leo", "Ada")))
        self.engine.add_rule("grandparent(?x, ?z) <- parent(?x, ?y), parent(?y, ?z)")

        self.assertEqual(
            ({"?grandchild": "Ada"},),
            self.engine.query_atom(Atom("grandparent", ("Mira", "?grandchild"))),
        )

    def test_legacy_symbolic_state_is_a_view_over_shared_inference(self):
        state = SymbolicState(self.engine)

        state.observe(tokenize("+ box color dark red"))
        query = state.observe(tokenize("? box color"))

        self.assertIs(state.knowledge, self.engine)
        self.assertEqual("dark red", state.resolve(query))
        self.assertEqual((("box", "color", "dark red"),), tuple(
            (fact.subject, fact.relation, fact.value)
            for fact in state.facts()
        ))

if __name__ == "__main__": unittest.main()
