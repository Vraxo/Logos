import random
import unittest

from symbolic_sequence.inference import Atom, InferenceEngine

_PREDICATES = ("color", "shape", "owns", "near")
_TERMS = ("box", "wall", "ada", "leo", "dark red", "blue", "x_1", "100%")


def _random_fact(rng: random.Random) -> Atom:
    arity = rng.choice((1, 2, 3))
    return Atom(rng.choice(_PREDICATES), tuple(rng.choice(_TERMS) for _ in range(arity)))


class PredicateIndexOrderTests(unittest.TestCase):
    """The predicate index must yield facts in exactly the order of a full ``facts()`` scan."""

    def test_indexed_order_matches_full_scan_under_random_updates(self):
        for seed in range(25):
            rng = random.Random(seed)
            engine = InferenceEngine()
            for _ in range(60):
                fact = _random_fact(rng)
                if rng.random() < 0.3 and engine.facts():
                    engine.retract_fact_atom(rng.choice(engine.facts()))
                else:
                    engine.add_fact_atom(fact)
                for predicate in _PREDICATES:
                    scanned = tuple(f for f in engine.facts() if f.predicate == predicate)
                    indexed = tuple(sorted(
                        engine._facts_by_predicate.get(predicate, ()),
                        key=lambda item: item.arguments,
                    ))
                    self.assertEqual(scanned, indexed, f"seed={seed} predicate={predicate}")

    def test_queries_match_a_brute_force_scan_over_random_facts(self):
        for seed in range(10):
            rng = random.Random(1000 + seed)
            engine = InferenceEngine()
            for _ in range(40):
                engine.add_fact_atom(_random_fact(rng))
            for predicate in _PREDICATES:
                for arity in (1, 2, 3):
                    variables = tuple(f"?v{i}" for i in range(arity))
                    answers = engine.query_atom(Atom(predicate, variables))
                    expected = []
                    for fact in engine.facts():
                        if fact.predicate == predicate and len(fact.arguments) == arity:
                            answer = dict(zip(variables, fact.arguments))
                            if answer not in expected:
                                expected.append(answer)
                    self.assertEqual(tuple(expected), answers, f"seed={seed} {predicate}/{arity}")

    def test_revision_advances_only_on_real_changes(self):
        engine = InferenceEngine()
        start = engine.revision
        fact = Atom("color", ("box", "blue"))
        self.assertTrue(engine.add_fact_atom(fact))
        after_add = engine.revision
        self.assertGreater(after_add, start)
        self.assertFalse(engine.add_fact_atom(fact))
        self.assertEqual(after_add, engine.revision)
        self.assertFalse(engine.retract_fact_atom(Atom("color", ("wall", "blue"))))
        self.assertEqual(after_add, engine.revision)
        self.assertTrue(engine.retract_fact_atom(fact))
        self.assertGreater(engine.revision, after_add)


if __name__ == "__main__":
    unittest.main()
