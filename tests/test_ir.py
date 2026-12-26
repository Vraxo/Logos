import json
import unittest

from symbolic_sequence import Atom, InferenceEngine
from symbolic_sequence.inference import Rule
from symbolic_sequence.ir import (
    CONSTANT,
    NO_PROOF,
    VARIABLE,
    Branch,
    ExecutionState,
    IRBuilder,
    IRProgram,
    IRValidationError,
    ProofNode,
    dumps,
    loads,
)


def _engine() -> InferenceEngine:
    engine = InferenceEngine()
    for fact in ("parent(Mira, Leo)", "parent(Leo, Ada)", "parent(Nia, Omar)", "owns(Mira, bicycle)"):
        engine.add_fact(fact)
    engine.add_rule("grandparent(?x, ?z) <- parent(?x, ?y), parent(?y, ?z)")
    engine.add_rule("ancestor(?x, ?y) <- parent(?x, ?y)")
    return engine


def _program() -> IRProgram:
    engine = _engine()
    return IRBuilder().build(engine.facts(), engine.rules())


def _mutate(program: IRProgram, **changes) -> IRProgram:
    data = program.to_dict()
    for key, value in changes.items():
        data[key] = value
    return IRProgram.from_dict(data)


class IRRoundTripTests(unittest.TestCase):
    def test_facts_and_rules_decode_to_the_engine_representation(self):
        engine = _engine()
        program = IRBuilder().build(engine.facts(), engine.rules())
        self.assertEqual(program.decode_facts(), engine.facts())
        self.assertEqual(program.decode_rules(), engine.rules())

    def test_json_round_trip_preserves_exact_state(self):
        state = ExecutionState(program=_program())
        restored = loads(dumps(state))
        self.assertEqual(restored, state)
        self.assertEqual(dumps(restored), dumps(state))

    def test_identical_input_produces_identical_bytes(self):
        self.assertEqual(dumps(ExecutionState(_program())), dumps(ExecutionState(_program())))

    def test_duplicate_facts_and_rules_are_interned_once(self):
        engine = _engine()
        builder = IRBuilder()
        facts = list(engine.facts()) + list(engine.facts())
        rules = list(engine.rules()) + list(engine.rules())
        program = builder.build(facts, rules)
        self.assertEqual(len(program.facts), len(engine.facts()))
        self.assertEqual(len(program.rule_head), len(engine.rules()))

    def test_constants_may_be_arbitrary_non_variable_strings(self):
        builder = IRBuilder()
        atom = Atom("said", ("red blue", "."))
        program = builder.build([atom])
        self.assertEqual(program.decode_facts(), (atom,))
        self.assertEqual(program.term_kinds[program.terms.index(".")], CONSTANT)

    def test_term_kinds_follow_variable_names(self):
        program = _program()
        for name, kind in zip(program.terms, program.term_kinds):
            self.assertEqual(kind == VARIABLE, name.startswith("?"), name)


class IRValidationTests(unittest.TestCase):
    def setUp(self):
        self.program = _program()

    def test_rejects_nonground_facts(self):
        builder = IRBuilder()
        builder.atom(Atom("parent", ("?x", "Leo")))
        with self.assertRaises(IRValidationError):
            builder.build(facts=[Atom("parent", ("?x", "Leo"))])

    def test_rejects_unsorted_or_duplicate_facts(self):
        data = self.program.to_dict()
        facts = list(data["facts"])
        data["facts"] = list(reversed(facts))
        with self.assertRaises(IRValidationError):
            IRProgram.from_dict(data)
        data["facts"] = facts + facts[:1]
        with self.assertRaises(IRValidationError):
            IRProgram.from_dict(data)

    def test_rejects_arity_mismatch_in_atom_rows(self):
        data = self.program.to_dict()
        data["atom_args"] = data["atom_args"][:-1]
        data["atom_offsets"] = data["atom_offsets"][:-1] + [len(data["atom_args"])]
        with self.assertRaises(IRValidationError):
            IRProgram.from_dict(data)

    def test_rejects_bad_offsets(self):
        data = self.program.to_dict()
        data["atom_offsets"] = [1] + data["atom_offsets"][1:]
        with self.assertRaises(IRValidationError):
            IRProgram.from_dict(data)

    def test_rejects_out_of_range_term_and_predicate_ids(self):
        data = self.program.to_dict()
        data["atom_args"] = [len(data["terms"])] + data["atom_args"][1:]
        with self.assertRaises(IRValidationError):
            IRProgram.from_dict(data)
        data = self.program.to_dict()
        data["atom_predicate"] = [len(data["predicates"])] + data["atom_predicate"][1:]
        with self.assertRaises(IRValidationError):
            IRProgram.from_dict(data)

    def test_rejects_kind_that_disagrees_with_name(self):
        data = self.program.to_dict()
        kinds = list(data["term_kinds"])
        index = data["terms"].index("Mira")
        kinds[index] = VARIABLE
        data["term_kinds"] = kinds
        with self.assertRaises(IRValidationError):
            IRProgram.from_dict(data)

    def test_rejects_head_variable_absent_from_body(self):
        builder = IRBuilder()
        with self.assertRaises(IRValidationError):
            builder.build(rules=[Rule(Atom("p", ("?x",)), (Atom("q", ("a",)),))])

    def test_rejects_empty_rule_body(self):
        data = self.program.to_dict()
        data["rule_body"] = []
        data["rule_body_offsets"] = [0] * len(data["rule_head"]) + [0]
        with self.assertRaises(IRValidationError):
            IRProgram.from_dict(data)

    def test_rejects_booleans_in_integer_buffers(self):
        data = self.program.to_dict()
        data["facts"] = [True] + data["facts"][1:]
        with self.assertRaises(IRValidationError):
            IRProgram.from_dict(data)

    def test_rejects_wrong_format_version_and_missing_fields(self):
        state = ExecutionState(self.program)
        document = json.loads(dumps(state))
        document["version"] = 999
        with self.assertRaises(IRValidationError):
            loads(json.dumps(document))
        document = json.loads(dumps(state))
        document["format"] = "other"
        with self.assertRaises(IRValidationError):
            loads(json.dumps(document))
        document = json.loads(dumps(state))
        del document["state"]["program"]["facts"]
        with self.assertRaises(IRValidationError):
            loads(json.dumps(document))
        with self.assertRaises(IRValidationError):
            loads("{not json")


class ExecutionStateTests(unittest.TestCase):
    def setUp(self):
        self.program = _program()
        self.mira = self.program.terms.index("Mira")
        self.leo = self.program.terms.index("Leo")

    def _fact_proof(self):
        fact = self.program.facts[0]
        return ProofNode(atom=fact, rule=-1, premises=())

    def test_round_trip_with_frontier_proofs_and_tokens(self):
        fact = self.program.facts[0]
        head = self.program.rule_head[0]
        proofs = (self._fact_proof(), ProofNode(atom=head, rule=0, premises=(0,) * len(self.program.rule_body_atoms(0))))
        state = ExecutionState(
            program=self.program,
            frontier=(Branch(goals=(fact,), bindings=(), proof=1),),
            proofs=proofs,
            tokens=(self.mira,),
        )
        self.assertEqual(loads(dumps(state)), state)

    def test_rejects_forward_proof_reference(self):
        fact = self.program.facts[0]
        head = self.program.rule_head[0]
        with self.assertRaises(IRValidationError):
            ExecutionState(
                self.program,
                proofs=(ProofNode(atom=head, rule=0, premises=(1, 1)), ProofNode(atom=fact)),
            )

    def test_rejects_proof_with_wrong_premise_count(self):
        head = self.program.rule_head[0]
        with self.assertRaises(IRValidationError):
            ExecutionState(self.program, proofs=(ProofNode(atom=head, rule=0, premises=()),))

    def test_rejects_fact_proof_for_non_stored_atom(self):
        non_fact = next(a for a in range(len(self.program.atom_predicate)) if a not in self.program.facts)
        with self.assertRaises(IRValidationError):
            ExecutionState(self.program, proofs=(ProofNode(atom=non_fact),))

    def test_rejects_dangling_branch_proof(self):
        with self.assertRaises(IRValidationError):
            ExecutionState(self.program, frontier=(Branch(goals=(0,), proof=0),))
        ExecutionState(self.program, frontier=(Branch(goals=(0,), proof=NO_PROOF),))

    def test_rejects_binding_to_constant_key_or_unsorted_keys(self):
        variables = [i for i, k in enumerate(self.program.term_kinds) if k == VARIABLE]
        self.assertTrue(len(variables) >= 2)
        a, b = sorted(variables)[:2]
        with self.assertRaises(IRValidationError):
            ExecutionState(self.program, frontier=(Branch(goals=(0,), bindings=((self.mira, self.leo),)),))
        with self.assertRaises(IRValidationError):
            ExecutionState(self.program, frontier=(Branch(goals=(0,), bindings=((b, self.leo), (a, self.leo))),))

    def test_rejects_variable_token(self):
        variable = next(i for i, k in enumerate(self.program.term_kinds) if k == VARIABLE)
        with self.assertRaises(IRValidationError):
            ExecutionState(self.program, tokens=(variable,))


if __name__ == "__main__":
    unittest.main()
