import random
import unittest

from symbolic_sequence import Atom, InferenceEngine
from symbolic_sequence.inference import parse_atom
from symbolic_sequence.ir import IRBuilder, dumps, loads
from symbolic_sequence.ir_executor import IRExecutor, ProofTree, ProofVerificationError

CONSTANTS = ("a", "b", "c", "d")
VARIABLES = ("?x", "?y", "?z")
PREDICATES = {"p": 2, "q": 1, "r": 2}


def _random_term(rng, variables_allowed=True):
    if variables_allowed and rng.random() < 0.5:
        return rng.choice(VARIABLES)
    return rng.choice(CONSTANTS)


def _random_engine(rng):
    engine = InferenceEngine()
    for _ in range(rng.randint(0, 8)):
        name = rng.choice(list(PREDICATES))
        args = tuple(rng.choice(CONSTANTS) for _ in range(PREDICATES[name]))
        engine.add_fact(f"{name}({', '.join(args)})")
    for _ in range(rng.randint(0, 4)):
        body = []
        for _ in range(rng.randint(1, 3)):
            name = rng.choice(list(PREDICATES))
            body.append(f"{name}({', '.join(_random_term(rng) for _ in range(PREDICATES[name]))})")
        body_variables = sorted({v for part in body for v in VARIABLES if v in part})
        if not body_variables:
            continue
        head_name = rng.choice(list(PREDICATES))
        head_args = [rng.choice(body_variables + list(CONSTANTS)) for _ in range(PREDICATES[head_name])]
        try:
            engine.add_rule(f"{head_name}({', '.join(head_args)}) <- {', '.join(body)}")
        except ValueError:
            continue  # Head variables must occur in the body; skip such draws.
    return engine


def _random_query(rng):
    name = rng.choice(list(PREDICATES))
    args = tuple(_random_term(rng) for _ in range(PREDICATES[name]))
    return parse_atom(f"{name}({', '.join(args)})")


class IRExecutorParityTests(unittest.TestCase):
    def assertParity(self, engine, goal):
        program = IRBuilder().build(engine.facts(), engine.rules())
        executor = IRExecutor(program)
        self.assertEqual(executor.query(goal), engine.query_atom(goal), f"goal {goal}")

    def test_grandparent_and_recursive_ancestor(self):
        engine = InferenceEngine()
        for fact in ("parent(Mira, Leo)", "parent(Leo, Ada)", "parent(Nia, Omar)"):
            engine.add_fact(fact)
        engine.add_rule("grandparent(?x, ?z) <- parent(?x, ?y), parent(?y, ?z)")
        engine.add_rule("ancestor(?x, ?y) <- parent(?x, ?y)")
        engine.add_rule("ancestor(?x, ?z) <- parent(?x, ?y), ancestor(?y, ?z)")
        for query in ("grandparent(Mira, ?g)", "ancestor(?a, ?d)", "ancestor(Mira, Ada)",
                      "parent(?a, ?b)", "nope(?x)", "parent(?x, ?x)"):
            self.assertParity(engine, parse_atom(query))

    def test_cyclic_rules_terminate_with_identical_answers(self):
        engine = InferenceEngine()
        engine.add_fact("p(a, b)")
        engine.add_rule("p(?y, ?x) <- p(?x, ?y)")
        engine.add_rule("p(?x, ?z) <- p(?x, ?y), p(?y, ?z)")
        self.assertParity(engine, parse_atom("p(?u, ?v)"))
        self.assertParity(engine, parse_atom("p(a, a)"))

    def test_repeated_variables_and_unknown_constants(self):
        engine = InferenceEngine()
        engine.add_fact("r(a, a)")
        engine.add_fact("r(a, b)")
        self.assertParity(engine, parse_atom("r(?x, ?x)"))
        self.assertParity(engine, parse_atom("r(zzz, ?x)"))
        self.assertParity(engine, parse_atom("r(a)"))

    def test_empty_program(self):
        self.assertParity(InferenceEngine(), parse_atom("p(?x, ?y)"))

    def test_randomized_programs_match_engine_exactly(self):
        rng = random.Random(20261226)
        for _ in range(150):
            engine = _random_engine(rng)
            for _ in range(6):
                self.assertParity(engine, _random_query(rng))

    def test_serialized_program_gives_identical_answers(self):
        engine = InferenceEngine()
        engine.add_fact("parent(Mira, Leo)")
        engine.add_fact("parent(Leo, Ada)")
        engine.add_rule("ancestor(?x, ?z) <- parent(?x, ?y), ancestor(?y, ?z)")
        engine.add_rule("ancestor(?x, ?y) <- parent(?x, ?y)")
        from symbolic_sequence.ir import ExecutionState
        state = ExecutionState(IRBuilder().build(engine.facts(), engine.rules()))
        restored = loads(dumps(state))
        goal = parse_atom("ancestor(?a, ?d)")
        self.assertEqual(IRExecutor(restored.program).query(goal), engine.query_atom(goal))


class IRProofTests(unittest.TestCase):
    def _executor(self, engine):
        return IRExecutor(IRBuilder().build(engine.facts(), engine.rules()))

    def _check_answers_have_valid_proofs(self, engine, goal):
        executor = self._executor(engine)
        expected = engine.query_atom(goal)
        pairs = executor.query_with_proofs(goal)
        self.assertEqual(tuple(answer for answer, _ in pairs), expected)
        for answer, tree in pairs:
            executor.verify_proof(tree)  # Raises on an invalid derivation.
            self.assertTrue(self._proof_root_matches(executor, goal, answer, tree))
        return executor, pairs

    def _proof_root_matches(self, executor, goal, answer, tree):
        # The root conclusion must be an instance of the goal under the reported answer.
        terms = [answer.get(x, x) for x in goal.arguments]
        expected = tuple(executor._encode(t) for t in terms)
        return tree.atom[1] == expected and tree.atom[0] == executor._predicate_id(goal.predicate)

    def test_every_answer_has_a_verified_derivation(self):
        engine = InferenceEngine()
        for fact in ("parent(Mira, Leo)", "parent(Leo, Ada)", "parent(Nia, Omar)"):
            engine.add_fact(fact)
        engine.add_rule("grandparent(?x, ?z) <- parent(?x, ?y), parent(?y, ?z)")
        engine.add_rule("ancestor(?x, ?y) <- parent(?x, ?y)")
        engine.add_rule("ancestor(?x, ?z) <- parent(?x, ?y), ancestor(?y, ?z)")
        for query in ("grandparent(Mira, ?g)", "ancestor(?a, ?d)", "parent(?a, ?b)"):
            self._check_answers_have_valid_proofs(engine, parse_atom(query))

    def test_fact_answers_have_fact_proofs(self):
        engine = InferenceEngine()
        engine.add_fact("owns(Mira, bicycle)")
        executor, pairs = self._check_answers_have_valid_proofs(engine, parse_atom("owns(?w, ?t)"))
        self.assertIsNone(pairs[0][1].rule)
        self.assertEqual(pairs[0][1].premises, ())

    def test_randomized_answers_all_have_verified_proofs(self):
        rng = random.Random(7)
        checked = 0
        for _ in range(60):
            engine = _random_engine(rng)
            for _ in range(5):
                goal = _random_query(rng)
                _, pairs = self._check_answers_have_valid_proofs(engine, goal)
                checked += len(pairs)
        self.assertGreater(checked, 50)

    def test_tampered_derivations_are_rejected(self):
        engine = InferenceEngine()
        engine.add_fact("parent(Mira, Leo)")
        engine.add_fact("parent(Leo, Ada)")
        engine.add_rule("grandparent(?x, ?z) <- parent(?x, ?y), parent(?y, ?z)")
        executor = self._executor(engine)
        [(answer, tree)] = executor.query_with_proofs(parse_atom("grandparent(Mira, ?g)"))
        executor.verify_proof(tree)
        # Swap the two premises: the shared variable no longer binds consistently.
        swapped = ProofTree(tree.atom, tree.rule, tuple(reversed(tree.premises)))
        with self.assertRaises(ProofVerificationError):
            executor.verify_proof(swapped)
        # Claim a non-stored fact as a leaf.
        bogus_leaf = ProofTree(tree.premises[0].atom, None, ())
        bogus_root = ProofTree(tree.atom, tree.rule, (bogus_leaf, tree.premises[0]))
        with self.assertRaises(ProofVerificationError):
            executor.verify_proof(bogus_root)
        # Drop a premise.
        with self.assertRaises(ProofVerificationError):
            executor.verify_proof(ProofTree(tree.atom, tree.rule, tree.premises[:1]))


if __name__ == "__main__":
    unittest.main()
