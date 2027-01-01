import random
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
from symbolic_sequence.ir_continuation import IRSymbolicContinuation

VARIABLES = ("x", "y", "z")
CONSTANTS = ("a", "b", "c")
EXPRESSIONS = ("A", "B")
PREDICATES = {"p": 2, "q": 1}


def _record(decision):
    token = decision.token.value if decision.token is not None else None
    return (decision.status, token, decision.alternatives, decision.derivations, decision.proofs)


def _transcript(kernel, steps):
    """Record inspect and advance decisions, then the committed tokens.

    An exception is recorded as a row too, so both kernels must fail identically.
    """
    rows = []
    for _ in range(steps):
        try:
            rows.append(("inspect", _record(kernel.inspect_next())))
            decision = kernel.advance()
            rows.append(("advance", _record(decision)))
        except (ValueError, TypeError, RuntimeError) as error:
            rows.append(("error", type(error).__name__, str(error)))
            break
        if decision.status not in ("ready",):
            break
    return rows, tuple(token.value for token in kernel.generated)


def _both(goal, rules, *, knowledge=None, steps=12, maximum_expansions=400, maximum_depth=12):
    options = dict(knowledge=knowledge, maximum_expansions=maximum_expansions, maximum_depth=maximum_depth)
    engine_rows = _transcript(SymbolicContinuation(goal, rules, **options), steps)
    ir_rows = _transcript(IRSymbolicContinuation(goal, rules, **options), steps)
    return engine_rows, ir_rows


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
        SequenceRewriteRule(
            "relation-surface",
            Expression("Relation", (Variable("relation"),)),
            (Terminal(Variable("relation")),),
        ),
    )


def _owner_rules():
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


def _random_rules(rng):
    rules = []
    for index in range(rng.randint(1, 4)):
        pattern_args = tuple(
            Variable(rng.choice(VARIABLES)) if rng.random() < 0.6 else rng.choice(CONSTANTS)
            for _ in range(rng.randint(1, 2))
        )
        pattern = Expression(rng.choice(EXPRESSIONS), pattern_args)
        premises = []
        for _ in range(rng.randint(0, 2)):
            predicate = rng.choice(list(PREDICATES))
            arguments = tuple(
                f"?{rng.choice(VARIABLES)}" if rng.random() < 0.6 else rng.choice(CONSTANTS)
                for _ in range(PREDICATES[predicate])
            )
            premises.append(Atom(predicate, arguments))
        bound = sorted(
            {a.name for a in pattern_args if isinstance(a, Variable)}
            | {a[1:] for p in premises for a in p.arguments if a.startswith("?")}
        )
        replacement = []
        for _ in range(rng.randint(1, 3)):
            choice = rng.random()
            if choice < 0.35 or not bound:
                replacement.append(Terminal(rng.choice(CONSTANTS)))
            elif choice < 0.6:
                replacement.append(Terminal(Variable(rng.choice(bound))))
            else:
                args = tuple(
                    Variable(rng.choice(bound)) if (bound and rng.random() < 0.6) else rng.choice(CONSTANTS)
                    for _ in range(rng.randint(1, 2))
                )
                replacement.append(Expression(rng.choice(EXPRESSIONS), args))
        try:
            rules.append(SequenceRewriteRule(f"rule-{index}", pattern, tuple(replacement), tuple(premises)))
        except (ValueError, TypeError):
            continue
    return tuple(rules)


def _random_knowledge(rng):
    knowledge = InferenceEngine()
    for _ in range(rng.randint(0, 6)):
        predicate = rng.choice(list(PREDICATES))
        arguments = tuple(rng.choice(CONSTANTS) for _ in range(PREDICATES[predicate]))
        knowledge.add_fact(f"{predicate}({', '.join(arguments)})")
    return knowledge


def _random_goal(rng, rules=()):
    if rules and rng.random() < 0.8:
        # Start from a rule's pattern so that a derivation is likely.
        pattern = rng.choice(rules).pattern
        arguments = tuple(
            rng.choice(CONSTANTS) if isinstance(argument, Variable) else argument
            for argument in pattern.arguments
        )
        return Expression(pattern.name, arguments)
    return Expression(
        rng.choice(EXPRESSIONS),
        tuple(Variable(rng.choice(VARIABLES)) if rng.random() < 0.2 else rng.choice(CONSTANTS)
              for _ in range(rng.randint(1, 2))),
    )


class IRContinuationParityTests(unittest.TestCase):
    def assertParity(self, goal, rules, **options):
        engine_rows, ir_rows = _both(goal, rules, **options)
        self.assertEqual(ir_rows, engine_rows)
        return engine_rows

    def test_statement_construction_matches_python_kernel(self):
        goal = Expression("Statement", ("Mira", "owns", "bicycle"))
        rows, tokens = self.assertParity(goal, _statement_rules())
        self.assertEqual(tokens[:2], ("<assistant>", "Mira"))

    def test_premise_driven_single_answer_matches(self):
        knowledge = InferenceEngine()
        knowledge.add_fact("owns(Mira, bicycle)")
        rows, tokens = self.assertParity(Expression("Says", ("Mira",)), _owner_rules(), knowledge=knowledge)
        self.assertEqual(tokens, ("bicycle",))

    def test_ambiguous_premise_answers_match(self):
        knowledge = InferenceEngine()
        knowledge.add_fact("owns(Mira, bicycle)")
        knowledge.add_fact("owns(Mira, scooter)")
        rows, tokens = self.assertParity(Expression("Says", ("Mira",)), _owner_rules(), knowledge=knowledge)
        self.assertEqual(rows[0][1][0], "ambiguous")

    def test_blocked_and_limit_outcomes_match(self):
        rows, _ = self.assertParity(Expression("Says", ("Mira",)), _owner_rules(), knowledge=InferenceEngine())
        self.assertEqual(rows[0][1][0], "blocked")
        fan_out = (
            SequenceRewriteRule("left", Expression("A", ()), (Terminal("x"),)),
            SequenceRewriteRule("right", Expression("A", ()), (Terminal("y"),)),
        )
        rows, _ = self.assertParity(Expression("A", ()), fan_out, maximum_expansions=1)
        self.assertEqual(rows[0][1][0], "limit")
        recursive = (SequenceRewriteRule("loop", Expression("A", ()), (Expression("A", ()),)),)
        rows, _ = self.assertParity(Expression("A", ()), recursive, maximum_expansions=5, maximum_depth=5)
        self.assertEqual(rows[0][1][0], "blocked")

    def test_completion_matches(self):
        rules = (SequenceRewriteRule("done", Expression("A", ()), ()),)
        rows, tokens = self.assertParity(Expression("A", ()), rules)
        self.assertEqual(rows[-1][1][0], "complete")
        self.assertEqual(tokens, ())

    def test_invalid_arguments_are_rejected_like_the_python_kernel(self):
        with self.assertRaises(TypeError):
            IRSymbolicContinuation("not an expression", ())
        with self.assertRaises(ValueError):
            IRSymbolicContinuation(Expression("A", ()), (), maximum_depth=0)

    def test_randomized_programs_match_python_kernel(self):
        rng = random.Random(20261228)
        compared = 0
        outcomes = set()
        for _ in range(150):
            rules = _random_rules(rng)
            knowledge = _random_knowledge(rng) if rng.random() < 0.8 else None
            goal = _random_goal(rng, rules)
            (engine_rows, engine_tokens), (ir_rows, ir_tokens) = _both(goal, rules, knowledge=knowledge)
            self.assertEqual(ir_rows, engine_rows, f"goal={goal} rules={rules}")
            self.assertEqual(ir_tokens, engine_tokens)
            compared += len(engine_rows)
            outcomes.update(row[1][0] for row in engine_rows)
        self.assertGreater(compared, 150)
        self.assertIn("ready", outcomes)
        self.assertIn("blocked", outcomes)
        self.assertIn("complete", outcomes)


class IRContinuationProviderAndLiveKnowledgeTests(unittest.TestCase):
    def test_rule_provider_matches_python_kernel(self):
        def provider(expression):
            if expression.name == "Says":
                return (SequenceRewriteRule(
                    "provided-echo",
                    Expression("Says", (Variable("who"),)),
                    (Terminal(Variable("who")), Terminal("said")),
                ),)
            return ()

        goal = Expression("Says", ("Mira",))
        options = dict(rule_provider=provider)
        engine_rows = _transcript(SymbolicContinuation(goal, _owner_rules()[1:], **options), 6)
        ir_rows = _transcript(IRSymbolicContinuation(goal, _owner_rules()[1:], **options), 6)
        self.assertEqual(ir_rows, engine_rows)
        self.assertEqual(engine_rows[1], ("Mira", "said"))  # (rows, committed tokens)

    def test_provider_is_called_for_every_expansion(self):
        seen = {"python": [], "ir": []}

        def recording(name, factory):
            def provider(expression):
                seen[name].append(expression.name)
                return ()
            return provider

        goal = Expression("Greeting", ())
        rules = _owner_rules()
        _transcript(SymbolicContinuation(goal, rules, rule_provider=recording("python", None)), 6)
        _transcript(IRSymbolicContinuation(goal, rules, rule_provider=recording("ir", None)), 6)
        self.assertEqual(seen["ir"], seen["python"])
        self.assertTrue(seen["python"])

    def test_provider_type_errors_match(self):
        def bad_provider(expression):
            return ("not a rule",)

        goal = Expression("Greeting", ())
        with self.assertRaises(TypeError):
            SymbolicContinuation(goal, (), rule_provider=bad_provider).inspect_next()
        with self.assertRaises(TypeError):
            IRSymbolicContinuation(goal, (), rule_provider=bad_provider).inspect_next()
        with self.assertRaises(TypeError):
            IRSymbolicContinuation(goal, (), rule_provider="not callable")

    def test_knowledge_added_between_steps_is_seen_like_the_engine(self):
        knowledge = InferenceEngine()
        goal = Expression("Says", ("Mira",))
        engine_kernel = SymbolicContinuation(goal, _owner_rules(), knowledge=knowledge)
        ir_kernel = IRSymbolicContinuation(goal, _owner_rules(), knowledge=knowledge)

        self.assertEqual(_record(ir_kernel.inspect_next()), _record(engine_kernel.inspect_next()))
        self.assertEqual(_record(ir_kernel.inspect_next()).__getitem__(0), "blocked")

        knowledge.add_fact("owns(Mira, bicycle)")
        ir_decision = ir_kernel.advance()
        engine_decision = engine_kernel.advance()
        self.assertEqual(_record(ir_decision), _record(engine_decision))
        self.assertEqual(ir_decision.status, "ready")
        self.assertEqual(ir_kernel.generated, engine_kernel.generated)


    def test_unchanged_knowledge_reuses_one_premise_program(self):
        knowledge = InferenceEngine()
        knowledge.add_fact("owns(Mira, bicycle)")
        goal = Expression("Says", ("Mira",))
        kernel = IRSymbolicContinuation(goal, _owner_rules(), knowledge=knowledge)
        for _ in range(3):
            kernel.inspect_next()
            kernel.advance()
            if kernel.is_complete:
                break
        self.assertEqual(1, kernel.diagnostics["premise_executor_builds"])

    def test_knowledge_changed_by_a_provider_mid_call_is_seen_like_the_engine(self):
        def world():
            knowledge = InferenceEngine()
            knowledge.add_fact("owns(Mira, bicycle)")
            return knowledge

        def mutating_provider(knowledge):
            added = []

            def provider(expression):
                if not added:
                    added.append(True)
                    knowledge.add_fact("owns(Mira, sailboat)")
                return ()

            return provider

        goal = Expression("Says", ("Mira",))
        engine_world, ir_world = world(), world()
        engine_kernel = SymbolicContinuation(
            goal, _owner_rules(), knowledge=engine_world, rule_provider=mutating_provider(engine_world)
        )
        ir_kernel = IRSymbolicContinuation(
            goal, _owner_rules(), knowledge=ir_world, rule_provider=mutating_provider(ir_world)
        )
        self.assertEqual(_transcript(engine_kernel, 6), _transcript(ir_kernel, 6))


class IRContinuationMixedArityTests(unittest.TestCase):
    """The IR allows one arity per predicate name. The engine allows several, and the models use them."""

    def test_same_name_with_two_arities_matches_engine(self):
        knowledge = InferenceEngine()
        knowledge.add_fact("owns(Mira, bicycle)")
        knowledge.add_fact("owns(Mira, bicycle, garage)")
        rules = (
            SequenceRewriteRule(
                "pair-claim",
                Expression("Says", (Variable("who"),)),
                (Terminal(Variable("thing")),),
                premises=(Atom("owns", ("?who", "?thing")),),
            ),
            SequenceRewriteRule(
                "triple-claim",
                Expression("Says", (Variable("who"),)),
                (Terminal(Variable("place")),),
                premises=(Atom("owns", ("?who", "?thing", "?place")),),
            ),
        )
        engine_rows, ir_rows = _both(Expression("Says", ("Mira",)), rules, knowledge=knowledge)
        self.assertEqual(ir_rows, engine_rows)
        # Both arities contribute, and their first tokens conflict, so the decision is ambiguous.
        first_status, first_token, first_alternatives = ir_rows[0][0][1][:3]
        self.assertEqual(first_status, "ambiguous")
        self.assertEqual(first_alternatives, ("bicycle", "garage"))

    def test_arity_with_no_facts_is_blocked_like_the_engine(self):
        knowledge = InferenceEngine()
        knowledge.add_fact("owns(Mira, bicycle)")
        rules = (
            SequenceRewriteRule(
                "wrong-arity",
                Expression("Says", (Variable("who"),)),
                (Terminal("x"),),
                premises=(Atom("owns", ("?who", "?a", "?b")),),
            ),
        )
        engine_rows, ir_rows = _both(Expression("Says", ("Mira",)), rules, knowledge=knowledge)
        self.assertEqual(ir_rows, engine_rows)
        self.assertEqual(ir_rows[0][0][1][0], "blocked")

    def test_randomized_mixed_arity_knowledge_matches_engine(self):
        rng = random.Random(20261229)
        mixed_predicates = {"owns": (1, 2, 3), "near": (1, 2), "p": (1, 2)}
        compared = 0
        for _ in range(120):
            knowledge = InferenceEngine()
            for _ in range(rng.randint(1, 8)):
                name = rng.choice(list(mixed_predicates))
                arity = rng.choice(mixed_predicates[name])
                knowledge.add_fact(f"{name}({', '.join(rng.choice(CONSTANTS) for _ in range(arity))})")
            rules = []
            for index in range(rng.randint(1, 3)):
                premises = []
                variables = []
                for _ in range(rng.randint(1, 2)):
                    name = rng.choice(list(mixed_predicates))
                    arity = rng.choice(mixed_predicates[name])
                    arguments = tuple(
                        f"?{rng.choice(VARIABLES)}" if rng.random() < 0.7 else rng.choice(CONSTANTS)
                        for _ in range(arity)
                    )
                    variables.extend(a[1:] for a in arguments if a.startswith("?"))
                    premises.append(Atom(name, arguments))
                if not variables:
                    continue
                bound = sorted(set(variables))
                rules.append(SequenceRewriteRule(
                    f"mixed-{index}",
                    Expression("Says", (Variable(bound[0]),)),
                    (Terminal(Variable(bound[0])),),
                    tuple(premises),
                ))
            if not rules:
                continue
            goal = Expression("Says", (rng.choice(CONSTANTS),))
            (engine_rows, engine_tokens), (ir_rows, ir_tokens) = _both(goal, tuple(rules), knowledge=knowledge)
            self.assertEqual(ir_rows, engine_rows)
            self.assertEqual(ir_tokens, engine_tokens)
            compared += len(engine_rows)
        self.assertGreater(compared, 100)


if __name__ == "__main__":
    unittest.main()
