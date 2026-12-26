import random
import unittest

from symbolic_sequence import Atom, InferenceEngine
from symbolic_sequence.inference import parse_atom
from symbolic_sequence.ir import IRBuilder, dumps, loads
from symbolic_sequence.ir_executor import IRExecutor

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


if __name__ == "__main__":
    unittest.main()
