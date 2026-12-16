import unittest

from symbolic_sequence import DialogueContext, DialoguePlanner, SymbolicLanguageContinuation


class DialoguePlannerTests(unittest.TestCase):
    def setUp(self):
        self.planner = DialoguePlanner(SymbolicLanguageContinuation())

    def test_grounded_statement_becomes_confirmation(self):
        plan = self.planner.plan("The cat sat on the mat.")

        self.assertEqual("confirmation", plan.response_type)
        self.assertEqual("clause", plan.meanings[0]["kind"])

    def test_grounded_yes_no_question_uses_the_same_grounding_operation(self):
        plan = self.planner.plan("Did the cat sit on the mat?")

        self.assertEqual("confirmation", plan.response_type)
        self.assertEqual("yes_no_question", plan.meanings[0]["kind"])

    def test_response_decisions_include_meanings_for_the_language_generator(self):
        confirmation = self.planner.plan("The cat sat on the mat.")
        uncertainty = self.planner.plan("The cat sat on the chair.")

        self.assertEqual("confirmation_response", confirmation.response_meaning["kind"])
        self.assertEqual("uncertainty_response", uncertainty.response_meaning["kind"])
        language = SymbolicLanguageContinuation()
        affirmative = language.realize_meaning(confirmation.response_meaning)
        unknown = language.realize_meaning(uncertainty.response_meaning)
        self.assertEqual(("yes", "."), affirmative.generated_symbols)
        self.assertEqual(("i", "don't", "know", "."), unknown.generated_symbols)

    def test_ungrounded_claim_is_unknown_not_false(self):
        plan = self.planner.plan("The cat sat on the chair.")

        self.assertEqual("unknown", plan.response_type)

    def test_wh_question_binds_a_frame_argument_and_returns_a_realized_answer(self):
        plan = self.planner.plan("Who did the cat chase?")

        self.assertEqual("answer", plan.response_type)
        self.assertEqual(("The cat chased the mouse.",), plan.answers)

    def test_multiple_world_bindings_remain_ambiguous(self):
        plan = self.planner.plan("Where did the dog sit?")

        self.assertEqual("ambiguous", plan.response_type)
        self.assertEqual(2, len(plan.answers))

    def test_conditional_resolves_a_pronoun_from_its_antecedent(self):
        plan = self.planner.plan(
            "If the cat sat on the mat, then it chased the mouse."
        )

        self.assertEqual("confirmation", plan.response_type)
        self.assertEqual(
            "cat",
            plan.meanings[0]["operands"][1]["subject"]["value"],
        )

    def test_conditional_referent_is_retained_for_the_next_turn(self):
        first = self.planner.plan(
            "If the cat sat on the mat, then it chased the mouse."
        )
        follow_up = self.planner.plan("Where did it sit?")

        self.assertEqual("confirmation", first.response_type)
        self.assertEqual("answer", follow_up.response_type)
        self.assertEqual(("The cat sat on the mat.",), follow_up.answers)

    def test_conditional_is_true_when_both_clauses_are_supported(self):
        plan = self.planner.plan(
            "If the cat sat on the mat, then the dog sat on the rug."
        )

        self.assertEqual("confirmation", plan.response_type)
        self.assertEqual("implies", plan.meanings[0]["operator"])

    def test_conditional_is_false_when_true_antecedent_has_false_consequent(self):
        knowledge = self.planner._language._load_default_knowledge()
        knowledge["world_negative_facts"] = [
            {"predicate": "sits_on", "subject": "dog", "object": "chair"}
        ]
        planner = DialoguePlanner(SymbolicLanguageContinuation(knowledge))

        plan = planner.plan(
            "If the cat sat on the mat, then the dog sat on the chair."
        )

        self.assertEqual("negation", plan.response_type)

    def test_conditional_is_vacuously_true_when_antecedent_is_false(self):
        knowledge = self.planner._language._load_default_knowledge()
        knowledge["world_facts"] = [
            fact for fact in knowledge["world_facts"]
            if not (
                fact["predicate"] == "sits_on"
                and fact["subject"] == "cat"
                and fact["object"] == "mat"
            )
        ]
        knowledge["world_negative_facts"] = [
            {"predicate": "sits_on", "subject": "cat", "object": "mat"}
        ]
        planner = DialoguePlanner(SymbolicLanguageContinuation(knowledge))

        plan = planner.plan(
            "If the cat sat on the mat, then the dog sat on the chair."
        )

        self.assertEqual("confirmation", plan.response_type)

    def test_conditional_is_true_when_consequent_is_supported(self):
        plan = self.planner.plan(
            "If the cat sat on the chair, then the dog sat on the rug."
        )

        self.assertEqual("confirmation", plan.response_type)

    def test_conditional_remains_unknown_when_neither_side_decides_it(self):
        plan = self.planner.plan(
            "If the cat sat on the chair, then the dog sat on the chair."
        )

        self.assertEqual("unknown", plan.response_type)

    def test_contradictory_antecedent_does_not_make_a_conditional_true(self):
        knowledge = self.planner._language._load_default_knowledge()
        fact = {"predicate": "sits_on", "subject": "cat", "object": "mat"}
        knowledge["world_negative_facts"] = [fact]
        knowledge["world_facts"].append(fact)
        planner = DialoguePlanner(SymbolicLanguageContinuation(knowledge))

        plan = planner.plan(
            "If the cat sat on the mat, then the dog sat on the chair."
        )

        self.assertEqual("ambiguous", plan.response_type)

    def test_mixed_connectives_follow_standard_precedence(self):
        knowledge = self.planner._language._load_default_knowledge()
        knowledge["world_negative_facts"] = [
            {"predicate": "sits_on", "subject": "cat", "object": "chair"}
        ]
        planner = DialoguePlanner(SymbolicLanguageContinuation(knowledge))

        plan = planner.plan(
            "The cat sat on the chair and the dog sat on the rug or the bird sat on the branch."
        )

        self.assertEqual("confirmation", plan.response_type)
        self.assertEqual("or", plan.meanings[0]["operator"])
        self.assertEqual("and", plan.meanings[0]["operands"][0]["operator"])

    def test_conjunction_requires_every_clause_to_be_supported(self):
        supported = self.planner.plan(
            "The cat sat on the mat and the dog sat on the rug."
        )
        unknown = self.planner.plan(
            "The cat sat on the mat and the cat sat on the chair."
        )

        self.assertEqual("confirmation", supported.response_type)
        self.assertEqual("unknown", unknown.response_type)

    def test_pronoun_in_a_later_conjunct_resolves_to_the_previous_clause(self):
        plan = self.planner.plan(
            "The cat sat on the mat and it chased the mouse."
        )

        self.assertEqual("confirmation", plan.response_type)
        self.assertEqual("cat", plan.meanings[0]["operands"][1]["subject"]["value"])

    def test_world_evidence_disambiguates_a_compound_with_same_turn_coreference(self):
        knowledge = self.planner._language._load_default_knowledge()
        knowledge["lexicon"].append({
            "word": "cat",
            "category": "Noun",
            "meaning": {"entity": "dog", "initial_sound": "consonant"},
        })
        knowledge["world_negative_facts"] = [
            {"predicate": "chases", "subject": "dog", "object": "mouse"}
        ]
        planner = DialoguePlanner(SymbolicLanguageContinuation(knowledge))

        first = planner.plan(
            "The cat sat on the mat and it chased the mouse."
        )
        follow_up = planner.plan("Where did it sit?")

        self.assertEqual("confirmation", first.response_type)
        self.assertEqual("cat", first.meanings[0]["operands"][0]["subject"]["value"])
        self.assertEqual("cat", planner._context.salient_subject)
        self.assertEqual("unknown", follow_up.response_type)

    def test_same_turn_coreference_is_retained_for_the_next_user_turn(self):
        first = self.planner.plan(
            "The cat sat on the mat and it chased the mouse."
        )
        follow_up = self.planner.plan("Where did it sit?")

        self.assertEqual("confirmation", first.response_type)
        self.assertEqual(("The cat sat on the mat.",), follow_up.answers)

    def test_nested_conjuncts_update_referents_in_sequence(self):
        plan = self.planner.plan(
            "The cat sat on the mat and the dog sat on the rug and it chased the squirrel."
        )

        self.assertEqual("confirmation", plan.response_type)
        final_clause = plan.meanings[0]["operands"][1]["operands"][1]
        self.assertEqual("dog", final_clause["subject"]["value"])

    def test_last_conjunct_becomes_the_subject_of_the_next_turn(self):
        first = self.planner.plan(
            "The cat sat on the mat and the dog sat on the rug."
        )
        follow_up = self.planner.plan("It chased the squirrel.")

        self.assertEqual("confirmation", first.response_type)
        self.assertEqual("confirmation", follow_up.response_type)
        self.assertEqual("dog", follow_up.meanings[0]["subject"]["value"])

    def test_negative_clause_can_participate_in_a_logical_compound(self):
        knowledge = self.planner._language._load_default_knowledge()
        knowledge["world_negative_facts"] = [
            {"predicate": "sits_on", "subject": "cat", "object": "chair"}
        ]
        planner = DialoguePlanner(SymbolicLanguageContinuation(knowledge))

        plan = planner.plan(
            "The cat did not sit on the chair and the dog sat on the rug."
        )

        self.assertEqual("confirmation", plan.response_type)

    def test_contradictory_evidence_propagates_through_conjunction(self):
        knowledge = self.planner._language._load_default_knowledge()
        knowledge["world_negative_facts"] = [
            {"predicate": "sits_on", "subject": "cat", "object": "mat"}
        ]
        planner = DialoguePlanner(SymbolicLanguageContinuation(knowledge))

        plan = planner.plan(
            "The cat sat on the mat and the dog sat on the rug."
        )

        self.assertEqual("ambiguous", plan.response_type)

    def test_contradictory_evidence_propagates_through_disjunction(self):
        knowledge = self.planner._language._load_default_knowledge()
        knowledge["world_negative_facts"] = [
            {"predicate": "sits_on", "subject": "cat", "object": "mat"},
            {"predicate": "sits_on", "subject": "dog", "object": "chair"},
        ]
        planner = DialoguePlanner(SymbolicLanguageContinuation(knowledge))

        plan = planner.plan(
            "The cat sat on the mat or the dog sat on the chair."
        )

        self.assertEqual("ambiguous", plan.response_type)

    def test_disjunction_is_true_when_at_least_one_clause_is_supported(self):
        plan = self.planner.plan(
            "The cat sat on the mat or the dog sat on the chair."
        )

        self.assertEqual("confirmation", plan.response_type)

    def test_disjunction_is_unknown_when_neither_clause_has_evidence(self):
        plan = self.planner.plan(
            "The cat sat on the chair or the dog sat on the chair."
        )

        self.assertEqual("unknown", plan.response_type)

    def test_disjunction_is_false_when_every_clause_is_explicitly_refuted(self):
        knowledge = self.planner._language._load_default_knowledge()
        knowledge["world_negative_facts"] = [
            {"predicate": "sits_on", "subject": "cat", "object": "chair"},
            {"predicate": "sits_on", "subject": "dog", "object": "chair"},
        ]
        planner = DialoguePlanner(SymbolicLanguageContinuation(knowledge))

        plan = planner.plan(
            "The cat sat on the chair or the dog sat on the chair."
        )

        self.assertEqual("negation", plan.response_type)

    def test_one_explicitly_false_conjunct_refutes_the_whole_conjunction(self):
        knowledge = self.planner._language._load_default_knowledge()
        knowledge["world_negative_facts"] = [
            {"predicate": "sits_on", "subject": "cat", "object": "chair"}
        ]
        planner = DialoguePlanner(SymbolicLanguageContinuation(knowledge))

        plan = planner.plan(
            "The cat sat on the mat and the cat sat on the chair."
        )

        self.assertEqual("negation", plan.response_type)

    def test_explicit_negative_fact_produces_a_negative_response_meaning(self):
        knowledge = self.planner._language._load_default_knowledge()
        knowledge["world_negative_facts"] = [
            {"predicate": "sits_on", "subject": "cat", "object": "rug"}
        ]
        language = SymbolicLanguageContinuation(knowledge)
        planner = DialoguePlanner(language)

        plan = planner.plan("Did the cat sit on the rug?")

        self.assertEqual("negation", plan.response_type)
        self.assertEqual("negative", plan.response_meaning["response"])
        self.assertEqual(("no", "."), language.realize_meaning(plan.response_meaning).generated_symbols)

    def test_negative_copular_claims_use_explicit_polarity_evidence(self):
        supported = self.planner.plan("The cat is not white.")
        refuted = self.planner.plan("The cat is not black.")
        unknown = self.planner.plan("The cat is not blue.")

        self.assertEqual("confirmation", supported.response_type)
        self.assertEqual("negation", refuted.response_type)
        self.assertEqual("unknown", unknown.response_type)

    def test_locative_copular_wh_question_binds_the_prepositional_frame(self):
        plan = self.planner.plan("Where is the cat?")

        self.assertEqual("answer", plan.response_type)
        self.assertEqual(("The cat is in the house.",), plan.answers)

    def test_copular_property_wh_question_binds_the_adjective_slot(self):
        plan = self.planner.plan("What color is the cat?")

        self.assertEqual("answer", plan.response_type)
        self.assertEqual(("The cat is black.",), plan.answers)

    def test_property_queries_filter_by_the_declared_property(self):
        color = self.planner.plan("What color is the cat?")
        size = self.planner.plan("What size is the cat?")

        self.assertEqual(("The cat is black.",), color.answers)
        self.assertEqual(("The cat is small.",), size.answers)

    def test_adjective_property_is_part_of_the_composed_meaning(self):
        parsed = self.planner._language.parse_text("The cat is small.")

        self.assertEqual("complete", parsed.status)
        self.assertEqual(
            {"kind": "adjective", "property": "size", "value": "small"},
            parsed.meanings[0]["verb_phrase"]["complement"],
        )

    def test_copular_property_questions_use_true_false_and_unknown_evidence(self):
        positive = self.planner.plan("Is the cat black?")
        negative = self.planner.plan("Is the cat white?")
        unknown = self.planner.plan("Is the cat blue?")

        self.assertEqual("confirmation", positive.response_type)
        self.assertEqual("negation", negative.response_type)
        self.assertEqual("unknown", unknown.response_type)

    def test_negative_clause_is_evaluated_against_positive_and_negative_facts(self):
        knowledge = self.planner._language._load_default_knowledge()
        knowledge["world_negative_facts"] = [
            {"predicate": "sits_on", "subject": "cat", "object": "rug"}
        ]
        language = SymbolicLanguageContinuation(knowledge)
        planner = DialoguePlanner(language)

        refuted = planner.plan("The cat did not sit on the mat.")
        supported = planner.plan("The cat did not sit on the rug.")

        self.assertEqual("negation", refuted.response_type)
        self.assertEqual("confirmation", supported.response_type)

    def test_conflicting_positive_and_negative_facts_are_not_resolved_by_precedence(self):
        knowledge = self.planner._language._load_default_knowledge()
        fact = {"predicate": "sits_on", "subject": "cat", "object": "mat"}
        knowledge["world_negative_facts"] = [fact]
        language = SymbolicLanguageContinuation(knowledge)
        planner = DialoguePlanner(language)

        plan = planner.plan("Did the cat sit on the mat?")

        self.assertEqual("ambiguous", plan.response_type)

    def test_open_world_evidence_does_not_guess_between_ambiguous_meanings(self):
        knowledge = self.planner._language._load_default_knowledge()
        knowledge["lexicon"].append({
            "word": "cat",
            "category": "Noun",
            "meaning": {"entity": "dog", "initial_sound": "consonant"},
        })
        planner = DialoguePlanner(SymbolicLanguageContinuation(knowledge))

        plan = planner.plan("The cat sat on the mat.")

        self.assertEqual("ambiguous", plan.response_type)

    def test_explicit_negative_evidence_can_eliminate_an_ambiguous_meaning(self):
        knowledge = self.planner._language._load_default_knowledge()
        knowledge["lexicon"].append({
            "word": "cat",
            "category": "Noun",
            "meaning": {"entity": "dog", "initial_sound": "consonant"},
        })
        knowledge["world_negative_facts"] = [
            {"predicate": "sits_on", "subject": "dog", "object": "mat"}
        ]
        planner = DialoguePlanner(SymbolicLanguageContinuation(knowledge))

        plan = planner.plan("The cat sat on the mat.")

        self.assertEqual("confirmation", plan.response_type)
        self.assertEqual("cat", plan.meanings[0]["subject"]["value"])

    def test_all_explicitly_refuted_readings_produce_a_negative_response(self):
        knowledge = self.planner._language._load_default_knowledge()
        knowledge["lexicon"].append({
            "word": "cat",
            "category": "Noun",
            "meaning": {"entity": "dog", "initial_sound": "consonant"},
        })
        knowledge["world_negative_facts"] = [
            {"predicate": "sits_on", "subject": "cat", "object": "chair"},
            {"predicate": "sits_on", "subject": "dog", "object": "chair"},
        ]
        planner = DialoguePlanner(SymbolicLanguageContinuation(knowledge))

        plan = planner.plan("The cat sat on the chair.")

        self.assertEqual("negation", plan.response_type)

    def test_absence_of_positive_and_negative_facts_remains_unknown(self):
        plan = self.planner.plan("Did the cat sit on the rug?")

        self.assertEqual("unknown", plan.response_type)

    def test_follow_up_pronoun_resolves_to_the_previous_clause_subject(self):
        first = self.planner.plan("The cat sat on the mat.")
        follow_up = self.planner.plan("Where did it sit?")

        self.assertEqual("confirmation", first.response_type)
        self.assertEqual("answer", follow_up.response_type)
        self.assertEqual(("The cat sat on the mat.",), follow_up.answers)

    def test_wh_question_establishes_a_referent_for_the_next_turn(self):
        first = self.planner.plan("Where is the cat?")
        follow_up = self.planner.plan("Is it black?")

        self.assertEqual("answer", first.response_type)
        self.assertEqual(("The cat is in the house.",), first.answers)
        self.assertEqual("confirmation", follow_up.response_type)
        self.assertEqual("cat", follow_up.meanings[0]["subject"]["value"])

    def test_wh_question_reference_survives_another_wh_question(self):
        first = self.planner.plan("Where is the cat?")
        follow_up = self.planner.plan("What color is it?")

        self.assertEqual("answer", first.response_type)
        self.assertEqual("answer", follow_up.response_type)
        self.assertEqual(("The cat is black.",), follow_up.answers)

    def test_dialogue_context_is_separate_and_tracks_the_salient_entity(self):
        context = DialogueContext()
        planner = DialoguePlanner(SymbolicLanguageContinuation(), context)

        planner.plan("The cat sat on the mat.")

        self.assertEqual("cat", context.salient_entity)

    def test_same_reference_context_supports_a_different_verb_frame(self):
        self.planner.plan("The cat sat on the mat.")
        follow_up = self.planner.plan("Who did it chase?")

        self.assertEqual("answer", follow_up.response_type)
        self.assertEqual(("The cat chased the mouse.",), follow_up.answers)

    def test_subject_and_object_pronouns_resolve_to_distinct_discourse_roles(self):
        first = self.planner.plan("The cat chased the mouse.")
        follow_up = self.planner.plan("It chased it.")

        self.assertEqual("confirmation", first.response_type)
        self.assertEqual("confirmation", follow_up.response_type)
        self.assertEqual("cat", follow_up.meanings[0]["subject"]["value"])
        self.assertEqual(
            "mouse",
            follow_up.meanings[0]["verb_phrase"]["complement"]["object"]["value"],
        )

    def test_unresolved_pronoun_is_not_guessed_without_discourse_context(self):
        planner = DialoguePlanner(SymbolicLanguageContinuation())

        plan = planner.plan("Where did it sit?")

        self.assertEqual("unrecognized", plan.response_type)

    def test_reset_clears_temporary_discourse_references(self):
        self.planner.plan("The cat sat on the mat.")
        self.planner.reset()

        plan = self.planner.plan("Where did it sit?")

        self.assertEqual("unrecognized", plan.response_type)

    def test_unknown_wh_binding_is_not_guessed(self):
        plan = self.planner.plan("Where did the horse sit?")

        self.assertEqual("unknown", plan.response_type)

    def test_unrecognized_and_ambiguous_responses_have_grammar_meanings(self):
        unrecognized = self.planner.plan("hello")
        ambiguous = self.planner.plan("Where did the dog sit?")
        language = SymbolicLanguageContinuation()

        self.assertEqual("uncertainty_response", unrecognized.response_meaning["kind"])
        self.assertEqual("understand", unrecognized.response_meaning["verb"])
        self.assertEqual(
            ("i", "don't", "understand", "."),
            language.realize_meaning(unrecognized.response_meaning).generated_symbols,
        )
        self.assertEqual("ambiguity_response", ambiguous.response_meaning["kind"])
        self.assertEqual(
            ("there", "is", "more", "than", "one", "possible", "answer", "."),
            language.realize_meaning(ambiguous.response_meaning).generated_symbols,
        )

    def test_physical_transfer_updates_container_contents_across_turns(self):
        initial = self.planner.plan("A glass contains water.")
        transfer = self.planner.plan("You pour the water into a bottle.")
        glass = self.planner.plan("What is now inside the glass?")
        bottle = self.planner.plan("What is inside the bottle?")
        language = self.planner._language

        self.assertEqual("confirmation", initial.response_type)
        self.assertEqual("confirmation", transfer.response_type)
        self.assertEqual("answer", glass.response_type)
        self.assertEqual("answer", bottle.response_type)
        self.assertEqual(
            ("the", "glass", "is", "empty", "."),
            language.realize_meaning(glass.response_meaning).generated_symbols,
        )
        self.assertEqual(
            ("the", "bottle", "contains", "the", "water", "."),
            language.realize_meaning(bottle.response_meaning).generated_symbols,
        )

    def test_moving_a_container_preserves_its_nested_contents(self):
        self.planner.plan("A box contains a bottle.")
        self.planner.plan("The bottle contains water.")
        moved = self.planner.plan("You move the bottle into a cupboard.")
        answer = self.planner.plan("What is inside the cupboard?")
        realization = self.planner._language.realize_meaning(answer.response_meaning)

        self.assertEqual("confirmation", moved.response_type)
        self.assertEqual("answer", answer.response_type)
        self.assertEqual("complete", realization.status)
        self.assertEqual(
            ("the", "cupboard", "contains", "the", "bottle", "and",
             "the", "cupboard", "contains", "the", "water", "."),
            realization.generated_symbols,
        )

    def test_multiple_items_can_share_one_container(self):
        self.planner.plan("A box contains a key.")
        self.planner.plan("A box contains a coin.")
        answer = self.planner.plan("What is inside the box?")
        realization = self.planner._language.realize_meaning(answer.response_meaning)

        self.assertEqual("answer", answer.response_type)
        self.assertEqual("complete", realization.status)
        self.assertEqual(
            ("the", "box", "contains", "the", "coin", "and",
             "the", "box", "contains", "the", "key", "."),
            realization.generated_symbols,
        )

    def test_moving_one_item_preserves_other_items_in_the_source(self):
        self.planner.plan("A box contains a key.")
        self.planner.plan("A box contains a coin.")
        moved = self.planner.plan("You move the key into a drawer.")
        box = self.planner.plan("What is inside the box?")
        drawer = self.planner.plan("What is inside the drawer?")
        language = self.planner._language

        self.assertEqual("confirmation", moved.response_type)
        self.assertEqual(
            ("the", "box", "contains", "the", "coin", "."),
            language.realize_meaning(box.response_meaning).generated_symbols,
        )
        self.assertEqual(
            ("the", "drawer", "contains", "the", "key", "."),
            language.realize_meaning(drawer.response_meaning).generated_symbols,
        )

    def test_unavailable_item_is_not_created_by_a_transfer(self):
        moved = self.planner.plan("You move the key into a drawer.")
        drawer = self.planner.plan("What is inside the drawer?")

        self.assertEqual("unknown", moved.response_type)
        self.assertEqual(
            ("the", "drawer", "is", "empty", "."),
            self.planner._language.realize_meaning(drawer.response_meaning).generated_symbols,
        )

    def test_turning_a_lamp_updates_its_power_state(self):
        initial = self.planner.plan("The lamp is off.")
        action = self.planner.plan("You turn the lamp on.")
        on = self.planner.plan("Is the lamp on?")
        off = self.planner.plan("Is the lamp off?")

        self.assertEqual("confirmation", initial.response_type)
        self.assertEqual("confirmation", action.response_type)
        self.assertEqual("confirmation", on.response_type)
        self.assertEqual("negation", off.response_type)

    def test_closing_a_door_updates_its_state(self):
        initial = self.planner.plan("The door is open.")
        action = self.planner.plan("You close the door.")
        closed = self.planner.plan("Is the door closed?")
        open_state = self.planner.plan("Is the door open?")

        self.assertEqual("confirmation", initial.response_type)
        self.assertEqual("confirmation", action.response_type)
        self.assertEqual("confirmation", closed.response_type)
        self.assertEqual("negation", open_state.response_type)

    def test_opposite_action_reverses_the_current_property_value(self):
        self.planner.plan("The door is open.")
        self.planner.plan("You close the door.")
        reopened = self.planner.plan("You open the door.")
        open_state = self.planner.plan("Is the door open?")
        closed_state = self.planner.plan("Is the door closed?")

        self.assertEqual("confirmation", reopened.response_type)
        self.assertEqual("confirmation", open_state.response_type)
        self.assertEqual("negation", closed_state.response_type)

    def test_property_question_is_unknown_without_a_known_state(self):
        plan = self.planner.plan("Is the lamp on?")

        self.assertEqual("unknown", plan.response_type)

    def test_moving_an_entity_updates_its_location(self):
        initial = self.planner.plan("The person is in the room.")
        moved = self.planner.plan("You move the person into the garden.")
        location = self.planner.plan("Where is the person?")
        room = self.planner.plan("What is inside the room?")
        language = self.planner._language

        self.assertEqual("confirmation", initial.response_type)
        self.assertEqual("confirmation", moved.response_type)
        self.assertEqual("answer", location.response_type)
        self.assertEqual(
            ("the", "person", "is", "in", "the", "garden", "."),
            language.realize_meaning(location.response_meaning).generated_symbols,
        )
        self.assertEqual(
            ("the", "room", "is", "empty", "."),
            language.realize_meaning(room.response_meaning).generated_symbols,
        )

    def test_location_yes_no_questions_follow_a_move(self):
        self.planner.plan("The person is in the room.")
        self.planner.plan("You move the person into the garden.")
        garden = self.planner.plan("Is the person in the garden?")
        room = self.planner.plan("Is the person in the room?")

        self.assertEqual("confirmation", garden.response_type)
        self.assertEqual("negation", room.response_type)

    def test_location_question_falls_back_to_static_world_facts(self):
        plan = self.planner.plan("Is the cat in the house?")

        self.assertEqual("confirmation", plan.response_type)

    def test_object_pronoun_resolves_to_the_previous_subject(self):
        self.planner.plan("The door is open.")
        action = self.planner.plan("You close it.")
        closed = self.planner.plan("Is it closed?")
        opened = self.planner.plan("Is it open?")

        self.assertEqual("confirmation", action.response_type)
        self.assertEqual("confirmation", closed.response_type)
        self.assertEqual("negation", opened.response_type)

    def test_action_object_becomes_the_followup_discourse_focus(self):
        self.planner.plan("The lamp is off.")
        action = self.planner.plan("You turn it on.")
        on = self.planner.plan("Is it on?")
        off = self.planner.plan("Is it off?")

        self.assertEqual("confirmation", action.response_type)
        self.assertEqual("confirmation", on.response_type)
        self.assertEqual("negation", off.response_type)

    def test_removing_an_item_updates_container_contents(self):
        self.planner.plan("A box contains a key.")
        removed = self.planner.plan("You remove the key from the box.")
        box = self.planner.plan("What is inside the box?")
        location = self.planner.plan("Where is the key?")
        language = self.planner._language

        self.assertEqual("confirmation", removed.response_type)
        self.assertEqual(
            ("the", "box", "is", "empty", "."),
            language.realize_meaning(box.response_meaning).generated_symbols,
        )
        self.assertEqual("unknown", location.response_type)

    def test_removal_requires_the_item_to_be_in_the_named_source(self):
        removed = self.planner.plan("You remove the key from the box.")
        box = self.planner.plan("What is inside the box?")

        self.assertEqual("unknown", removed.response_type)
        self.assertEqual(
            ("the", "box", "is", "empty", "."),
            self.planner._language.realize_meaning(box.response_meaning).generated_symbols,
        )

    def test_remove_then_put_preserves_item_identity(self):
        self.planner.plan("A box contains a key.")
        removed = self.planner.plan("You remove it from the box.")
        placed = self.planner.plan("You put it into a drawer.")
        location = self.planner.plan("Where is the key?")
        box = self.planner.plan("What is inside the box?")
        drawer = self.planner.plan("What is inside the drawer?")
        language = self.planner._language

        self.assertEqual("confirmation", removed.response_type)
        self.assertEqual("confirmation", placed.response_type)
        self.assertEqual(
            ("the", "key", "is", "in", "the", "drawer", "."),
            language.realize_meaning(location.response_meaning).generated_symbols,
        )
        self.assertEqual(
            ("the", "box", "is", "empty", "."),
            language.realize_meaning(box.response_meaning).generated_symbols,
        )
        self.assertEqual(
            ("the", "drawer", "contains", "the", "key", "."),
            language.realize_meaning(drawer.response_meaning).generated_symbols,
        )

    def test_conflicting_containment_assertion_does_not_move_an_item(self):
        self.planner.plan("A box contains a key.")
        conflict = self.planner.plan("A drawer contains the key.")
        location = self.planner.plan("Where is the key?")

        self.assertEqual("unknown", conflict.response_type)
        self.assertEqual(
            ("the", "key", "is", "in", "the", "box", "."),
            self.planner._language.realize_meaning(location.response_meaning).generated_symbols,
        )

    def test_moving_a_quantity_conserves_counts_across_containers(self):
        self.planner.plan("The bowl contains three apples.")
        moved = self.planner.plan("You move one apple from the bowl into a box.")
        bowl = self.planner.plan("How many apples are in the bowl?")
        box = self.planner.plan("How many apples are in the box?")
        language = self.planner._language

        self.assertEqual("confirmation", moved.response_type)
        self.assertEqual(("two", "apples", "."), language.realize_meaning(bowl.response_meaning).generated_symbols)
        self.assertEqual(("one", "apple", "."), language.realize_meaning(box.response_meaning).generated_symbols)

    def test_adding_a_count_updates_the_total_quantity(self):
        self.planner.plan("The bowl contains three apples.")
        added = self.planner.plan("You add two apples to the bowl.")
        answer = self.planner.plan("How many apples are in the bowl?")
        realization = self.planner._language.realize_meaning(answer.response_meaning)

        self.assertEqual("confirmation", added.response_type)
        self.assertEqual("answer", answer.response_type)
        self.assertEqual("complete", realization.status)
        self.assertEqual(("five", "apples", "."), realization.generated_symbols)

    def test_quantity_reasoning_transfers_to_a_different_count_noun(self):
        self.planner.plan("The box contains four coins.")
        removed = self.planner.plan("You remove two coins from the box.")
        answer = self.planner.plan("How many coins are in the box?")
        realization = self.planner._language.realize_meaning(answer.response_meaning)

        self.assertEqual("confirmation", removed.response_type)
        self.assertEqual("answer", answer.response_type)
        self.assertEqual("complete", realization.status)
        self.assertEqual(("two", "coins", "."), realization.generated_symbols)

    def test_property_assertions_compose_with_conjunction(self):
        cat = self.planner.plan("The cat is black.")
        size = self.planner.plan("The cat is small.")
        both = self.planner.plan("The cat is black and the cat is small.")

        self.assertEqual("confirmation", cat.response_type)
        self.assertEqual("confirmation", size.response_type)
        self.assertEqual("confirmation", both.response_type)
        self.assertIs(
            self.planner._physical_world.knowledge,
            self.planner._language.knowledge,
        )

    def test_same_subject_adjective_conjunction_asserts_both_properties(self):
        combined = self.planner.plan("The cat is black and small.")
        color = self.planner.plan("Is the cat black?")
        size = self.planner.plan("Is the cat small?")

        self.assertEqual("confirmation", combined.response_type)
        self.assertEqual("confirmation", color.response_type)
        self.assertEqual("confirmation", size.response_type)

    def test_three_same_subject_adjectives_are_applied(self):
        knowledge = self.planner._language.knowledge
        combined = self.planner.plan("The lamp is black and small and on.")
        color = self.planner.plan("Is the lamp black?")
        size = self.planner.plan("Is the lamp small?")
        power = self.planner.plan("Is the lamp on?")

        self.assertEqual("confirmation", combined.response_type)
        self.assertEqual("confirmation", color.response_type)
        self.assertEqual("confirmation", size.response_type)
        self.assertEqual("confirmation", power.response_type)
        self.assertIs(self.planner._physical_world.knowledge, knowledge)
        self.assertEqual(
            {("color", "black"), ("size", "small"), ("power", "on")},
            {
                (answer["?property"], answer["?value"])
                for answer in knowledge.query("property(lamp,?property,?value)")
            },
        )

    def test_question_conjunction_evaluates_multiple_subjects(self):
        cat = self.planner.plan("The cat is black.")
        dog = self.planner.plan("The dog is white.")
        supported = self.planner.plan("Is the cat black and is the dog white?")
        refuted = self.planner.plan("Is the cat black and is the dog black?")

        self.assertEqual("confirmation", cat.response_type)
        self.assertEqual("confirmation", dog.response_type)
        self.assertEqual("confirmation", supported.response_type)
        self.assertEqual("negation", refuted.response_type)

    def test_recursive_question_conjunction_evaluates_three_subjects(self):
        self.planner.plan("The cat is black.")
        self.planner.plan("The dog is white.")
        self.planner.plan("The bird is small.")
        supported = self.planner.plan(
            "Is the cat black and is the dog white and is the bird small?"
        )
        refuted = self.planner.plan(
            "Is the cat black and is the dog black and is the bird small?"
        )

        self.assertEqual("confirmation", supported.response_type)
        self.assertEqual("negation", refuted.response_type)

    def test_false_question_clause_overrides_unknown_in_either_order(self):
        self.planner.plan("The person is in the room.")
        unknown_then_false = self.planner.plan(
            "Is the person small and is the person in the garden?"
        )
        false_then_unknown = self.planner.plan(
            "Is the person in the garden and is the person small?"
        )

        self.assertEqual("negation", unknown_then_false.response_type)
        self.assertEqual("negation", false_then_unknown.response_type)

    def test_question_disjunction_uses_three_valued_logic(self):
        self.planner.plan("The lamp is black and small and on.")
        true_or_false = self.planner.plan(
            "Is the lamp white or is the lamp black?"
        )
        false_or_unknown = self.planner.plan(
            "Is the lamp white or is the lamp closed?"
        )
        false_or_false = self.planner.plan(
            "Is the lamp white or is the lamp blue?"
        )

        self.assertEqual("confirmation", true_or_false.response_type)
        self.assertEqual("unknown", false_or_unknown.response_type)
        self.assertEqual("negation", false_or_false.response_type)

    def test_mixed_question_operators_preserve_precedence(self):
        self.planner.plan("The cat is white.")
        self.planner.plan("The dog is white.")
        self.planner.plan("The bird is small.")
        result = self.planner.plan(
            "Is the cat black and is the dog white or is the bird small?"
        )

        self.assertEqual("confirmation", result.response_type)

    def test_multi_property_wh_question_answers_each_requested_property(self):
        combined = self.planner.plan("The lamp is black and small and on.")
        answer = self.planner.plan("What color and size is the lamp?")
        realization = self.planner._language.realize_meaning(answer.response_meaning)

        self.assertEqual("confirmation", combined.response_type)
        self.assertEqual("answer", answer.response_type)
        self.assertEqual("complete", realization.status)
        self.assertEqual(
            ("the", "lamp", "is", "black", "and", "small", "."),
            realization.generated_symbols,
        )

    def test_questions_compose_three_same_subject_properties(self):
        combined = self.planner.plan("The lamp is black and small and on.")
        supported = self.planner.plan("Is the lamp black and small and on?")
        refuted = self.planner.plan("Is the lamp black and small and off?")

        self.assertEqual("confirmation", combined.response_type)
        self.assertEqual("confirmation", supported.response_type)
        self.assertEqual("negation", refuted.response_type)

    def test_removing_a_count_updates_the_remaining_quantity(self):
        initial = self.planner.plan("The bowl contains three apples.")
        removed = self.planner.plan("You remove one apple from the bowl.")
        answer = self.planner.plan("How many apples are in the bowl?")
        realization = self.planner._language.realize_meaning(answer.response_meaning)

        self.assertEqual("confirmation", initial.response_type)
        self.assertEqual("confirmation", removed.response_type)
        self.assertEqual("answer", answer.response_type)
        self.assertEqual("complete", realization.status)
        self.assertEqual(("two", "apples", "."), realization.generated_symbols)

    def test_containment_query_requires_the_inside_relation(self):
        self.planner.plan("A glass contains water.")

        plan = self.planner.plan("What is on the glass?")

        self.assertNotEqual("answer", plan.response_type)

    def test_transfer_without_a_known_source_does_not_create_contents(self):
        transfer = self.planner.plan("You pour the water into a bottle.")
        bottle = self.planner.plan("What is inside the bottle?")

        self.assertEqual("unknown", transfer.response_type)
        self.assertEqual("answer", bottle.response_type)
        self.assertEqual(
            ("the", "bottle", "is", "empty", "."),
            self.planner._language.realize_meaning(bottle.response_meaning).generated_symbols,
        )

    def test_reset_clears_physical_state(self):
        self.planner.plan("A glass contains water.")
        self.planner.reset()

        bottle = self.planner.plan("What is inside the glass?")

        self.assertEqual("answer", bottle.response_type)
        self.assertEqual(
            ("the", "glass", "is", "empty", "."),
            self.planner._language.realize_meaning(bottle.response_meaning).generated_symbols,
        )

    def test_unrecognized_language_is_distinct_from_unknown_world_facts(self):
        plan = self.planner.plan("blorp the cat.")

        self.assertEqual("unrecognized", plan.response_type)


if __name__ == "__main__":
    unittest.main()
