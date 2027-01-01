import copy
import json
from pathlib import Path
import unittest

from symbolic_sequence import Atom, InferenceEngine, SymbolicLanguageContinuation, Token, TokenStream, render


class SymbolicLanguageContinuationTests(unittest.TestCase):
    def setUp(self):
        self.model = SymbolicLanguageContinuation()

    def test_default_language_and_world_knowledge_load_from_separate_files(self):
        knowledge_directory = Path(__file__).parents[1] / "symbolic_sequence"
        with (knowledge_directory / "english_core.json").open("r", encoding="utf-8") as file:
            language = json.load(file)
        with (knowledge_directory / "world_core.json").open("r", encoding="utf-8") as file:
            world = json.load(file)

        self.assertNotIn("world_facts", language)
        self.assertEqual(world["facts"], self.model._load_default_knowledge()["world_facts"])
        self.assertEqual(9, len(world["facts"]))

    def test_then_composes_three_action_requests_recursively_in_order(self):
        parsed = self.model.parse_text(
            'Create a directory named project, then create a directory named docs inside it, '
            'then create a file named README.md inside it containing "Hello, world!".'
        )

        self.assertEqual("complete", parsed.status, repr(parsed.meanings))
        self.assertEqual(1, len(parsed.meanings))
        meaning = parsed.meanings[0]
        self.assertEqual("action_sequence", meaning["kind"])
        self.assertEqual("then", meaning["operator"])
        self.assertEqual(2, len(meaning["operands"]))
        self.assertEqual("action_request", meaning["operands"][0]["kind"])
        nested = meaning["operands"][1]
        self.assertEqual("action_sequence", nested["kind"])
        self.assertEqual("action_request", nested["operands"][0]["kind"])
        self.assertEqual(
            "direct_object_with_directory_path_in_container",
            nested["operands"][0]["action"]["complement"]["kind"],
        )
        self.assertEqual(
            "direct_object_with_path_in_container",
            nested["operands"][1]["action"]["complement"]["kind"],
        )

    def test_world_evidence_is_seeded_into_the_general_inference_engine(self):
        self.assertIsInstance(self.model.knowledge, InferenceEngine)
        self.assertTrue(self.model.knowledge.query("sits_on(cat,mat)"))
        self.assertTrue(
            self.model.knowledge.query(
                "world_negative(has_color,cat,white)"
            )
        )
        self.assertEqual(
            ({"?object": "mat"},),
            self.model.knowledge.query("sits_on(cat,?object)"),
        )

    def test_custom_world_evidence_is_visible_to_a_supplied_shared_engine(self):
        knowledge = self.model._load_default_knowledge()
        shared = InferenceEngine()
        language = SymbolicLanguageContinuation(knowledge, inference=shared)

        self.assertIs(language.knowledge, shared)
        self.assertTrue(shared.query("sits_on(cat,mat)"))
        self.assertTrue(
            shared.query("world_negative(has_color,cat,white)")
        )

    def test_dynamic_inference_facts_can_be_used_as_language_world_evidence(self):
        parsed = self.model.parse_text("The cat sat on the chair.")
        self.assertEqual("complete", parsed.status)

        self.model.knowledge.add_fact_atom(Atom("sits_on", ("cat", "chair")))

        self.assertEqual("true", self.model.evaluate_meanings(parsed.meanings).status)

    def test_cached_grammar_entries_refresh_after_knowledge_changes(self):
        original = self.model._productions_for_symbol(
            "Sentence",
            continuation_only=True,
        )
        records = self.model.knowledge.query_atom(
            Atom("grammar_production", ("Sentence", "?name", "?payload", "true"))
        )
        self.assertTrue(records)
        fact = Atom(
            "grammar_production",
            ("Sentence", records[0]["?name"], records[0]["?payload"], "true"),
        )

        self.assertTrue(self.model.knowledge.retract_fact_atom(fact))
        updated = self.model._productions_for_symbol(
            "Sentence",
            continuation_only=True,
        )
        self.assertEqual(len(original) - 1, len(updated))

        self.assertTrue(self.model.knowledge.add_fact_atom(fact))
        restored = self.model._productions_for_symbol(
            "Sentence",
            continuation_only=True,
        )
        self.assertEqual(original, restored)

    def test_cached_grammar_entries_do_not_leak_across_knowledge_engines(self):
        from symbolic_sequence.inference import InferenceEngine

        original = self.model._productions_for_symbol("Sentence", continuation_only=True)
        self.assertTrue(original)
        # Grammar lookups read stored facts, so no rule may derive them for this check to be valid.
        self.assertFalse(
            any(rule.head.predicate in {"grammar_production", "lexical_entry"} for rule in self.model.knowledge.rules())
        )
        removed = self.model.knowledge.query_atom(
            Atom("grammar_production", ("Sentence", "?name", "?payload", "true"))
        )[0]
        removed_fact = Atom("grammar_production", ("Sentence", removed["?name"], removed["?payload"], "true"))
        replacement = InferenceEngine()
        for fact in self.model.knowledge.facts():
            if fact != removed_fact:
                replacement.add_fact_atom(fact)
        # Pad with unrelated facts until both engines report the same revision, so a
        # revision-only check could not tell them apart.
        padding = 0
        while replacement.revision < self.model.knowledge.revision:
            padding += 1
            replacement.add_fact_atom(Atom("padding", (str(padding),)))
        self.assertEqual(self.model.knowledge.revision, replacement.revision)
        self.model.knowledge = replacement

        updated = self.model._productions_for_symbol("Sentence", continuation_only=True)
        self.assertEqual(len(original) - 1, len(updated))

    def test_grammar_lexicon_and_verb_frames_are_shared_inference_facts(self):
        self.assertTrue(
            self.model.knowledge.query_atom(
                Atom("language_start_symbol", ("Sentence",))
            )
        )
        self.assertTrue(
            self.model.knowledge.query_atom(
                Atom("grammar_production", ("Sentence", "?name", "?payload", "true"))
            )
        )
        self.assertTrue(
            self.model.knowledge.query_atom(
                Atom("lexical_entry", ("the", "?category", "?payload", "true"))
            )
        )
        self.assertTrue(
            self.model.knowledge.query_atom(
                Atom(
                    "verb_frame",
                    ("sit", "prepositional_phrase", "on", "__none__", "sits_on", "?payload"),
                )
            )
        )

    def test_semantic_frame_resolution_reads_the_shared_inference_store(self):
        parsed = self.model.parse_text("The cat sat on the mat.")
        self.assertEqual("complete", parsed.status)
        frame = self.model.knowledge.query_atom(
            Atom(
                "verb_frame",
                ("sit", "prepositional_phrase", "on", "__none__", "?predicate", "?payload"),
            )
        )
        self.assertEqual(1, len(frame))

        original = Atom(
            "verb_frame",
            (
                "sit",
                "prepositional_phrase",
                "on",
                "__none__",
                frame[0]["?predicate"],
                frame[0]["?payload"],
            ),
        )
        self.assertTrue(self.model.knowledge.retract_fact_atom(original))
        self.model.knowledge.add_fact_atom(
            Atom(
                "verb_frame",
                (
                    "sit",
                    "prepositional_phrase",
                    "on",
                    "__none__",
                    "located_on_new",
                    frame[0]["?payload"],
                ),
            )
        )

        self.assertEqual(
            ("located_on_new", "cat", "mat", "past"),
            self.model._fact_for_meaning(parsed.meanings[0]),
        )

    def test_removing_a_grammar_production_changes_language_parsing(self):
        sentence_productions = self.model.knowledge.query_atom(
            Atom("grammar_production", ("Sentence", "?name", "?payload", "?continuation"))
        )
        self.assertTrue(sentence_productions)
        self.assertEqual("complete", self.model.parse_text("The cat sat on the mat.").status)

        for record in sentence_productions:
            self.model.knowledge.retract_fact_atom(
                Atom(
                    "grammar_production",
                    (
                        "Sentence",
                        record["?name"],
                        record["?payload"],
                        record["?continuation"],
                    ),
                )
            )

        self.assertEqual(
            "unrecognized",
            self.model.parse_text("The cat sat on the mat.").status,
        )

    def test_removing_a_lexical_entry_changes_language_parsing(self):
        determiners = self.model.knowledge.query_atom(
            Atom("lexical_entry", ("the", "Determiner", "?payload", "?continuation"))
        )
        self.assertTrue(determiners)
        self.assertEqual("complete", self.model.parse_text("The cat sat on the mat.").status)

        for record in determiners:
            self.model.knowledge.retract_fact_atom(
                Atom("lexical_entry", ("the", "Determiner", record["?payload"], record["?continuation"]))
            )

        self.assertEqual(
            "unrecognized",
            self.model.parse_text("The cat sat on the mat.").status,
        )

    def test_returns_first_token_even_when_the_supported_suffix_is_longer(self):
        result = self.model.continue_text("the cat sat")

        self.assertEqual("proposed", result.status)
        self.assertEqual("on", result.next_symbol)

    def test_preserves_ambiguity_when_the_next_word_has_multiple_valid_forms(self):
        result = self.model.continue_text("the cat")

        self.assertEqual("ambiguous", result.status)
        self.assertCountEqual(("chased", "chases", "is", "sat", "sits"), result.alternatives)

    def test_raw_text_and_open_assistant_turn_use_the_same_continuation(self):
        raw = self.model.continue_text("the cat sat on the")

        stream = TokenStream()
        stream.append_turn("user", "Continue this prefix.")
        stream.append(Token("<assistant>"))
        stream.append_text("the cat sat on the")
        conversational = self.model.continue_sequence(stream)

        self.assertEqual(("proposed", "mat"), (raw.status, raw.next_symbol))
        self.assertEqual((raw.status, raw.next_symbol), (conversational.status, conversational.next_symbol))
        self.assertEqual("<user>", stream.values()[0])
        self.assertEqual("<assistant>", stream.values()[5])

    def test_completed_user_turn_is_followed_by_assistant_marker(self):
        stream = TokenStream()
        stream.append_turn("user", "Please continue.")

        result = self.model.continue_sequence(stream)

        self.assertEqual(("proposed", "<assistant>"), (result.status, result.next_symbol))

    def test_completed_assistant_turn_does_not_generate_another_text_token(self):
        stream = TokenStream()
        stream.append_turn("assistant", "The cat sat on the mat.")

        result = self.model.continue_sequence(stream)

        self.assertEqual("complete", result.status)
        self.assertIsNone(result.next_symbol)

    def test_meaning_generation_expands_the_grammar_lazily(self):
        parsed = self.model.parse_text("The cat sat on the rug.")
        self.assertEqual("complete", parsed.status)

        continuation = self.model.continuation_for_meaning(parsed.meanings[0])
        generated = []
        while True:
            decision = continuation.advance()
            if decision.status == "complete":
                break
            self.assertEqual("ready", decision.status)
            self.assertIsNotNone(decision.token)
            generated.append(decision.token.value)

        self.assertEqual("<assistant>", generated[0])
        self.assertEqual("</turn>", generated[-1])
        self.assertEqual(
            "The cat sat on the rug.",
            render(Token(value) for value in generated[1:-1]),
        )

    def test_meaning_generation_uses_sibling_features_to_choose_a_or_an(self):
        meaning = {
            "kind": "clause",
            "subject": {
                "kind": "entity",
                "value": "dog",
                "definiteness": "definite",
            },
            "verb_phrase": {
                "kind": "verb_phrase",
                "lemma": "sit",
                "tense": "past",
                "complement": {
                    "kind": "prepositional_phrase",
                    "relation": "on",
                    "object": {
                        "kind": "entity",
                        "value": "ottoman",
                        "definiteness": "indefinite",
                    },
                },
            },
            "ending": {
                "kind": "terminal_punctuation",
                "mark": ".",
                "sentence_type": "declarative",
            },
        }

        continuation = self.model.continuation_for_meaning(meaning)
        generated = []
        while True:
            decision = continuation.advance()
            if decision.status == "complete":
                break
            self.assertEqual("ready", decision.status)
            generated.append(decision.token.value)

        self.assertEqual(
            "The dog sat on an ottoman.",
            render(Token(value) for value in generated[1:-1]),
        )

    def test_completes_the_cat_sentence_from_static_world_knowledge(self):
        result = self.model.continue_text("the cat sat on the")

        self.assertEqual("proposed", result.status)
        self.assertEqual("mat", result.next_symbol)
        self.assertEqual(
            (("sits_on", "cat", "mat"),),
            tuple((item.predicate, item.subject, item.object) for item in result.derivations),
        )

    def test_same_general_grammar_completes_a_different_sentence(self):
        result = self.model.continue_text("the dog sat on a")

        self.assertEqual("proposed", result.status)
        self.assertEqual("rug", result.next_symbol)

    def test_multiple_supported_objects_remain_ambiguous(self):
        result = self.model.continue_text("the dog sat on the")

        self.assertEqual("ambiguous", result.status)
        self.assertCountEqual(("ottoman", "rug"), result.alternatives)

    def test_reuses_static_grammar_for_a_third_entity(self):
        result = self.model.continue_text("the bird sat on the")

        self.assertEqual("proposed", result.status)
        self.assertEqual("branch", result.next_symbol)

    def test_uses_the_same_grammar_engine_for_a_direct_object(self):
        result = self.model.continue_text("the cat chased the")

        self.assertEqual("proposed", result.status)
        self.assertEqual("mouse", result.next_symbol)
        self.assertEqual(
            (("chases", "cat", "mouse"),),
            tuple((item.predicate, item.subject, item.object) for item in result.derivations),
        )

    def test_direct_object_frame_generalizes_to_another_entity_pair(self):
        result = self.model.continue_text("the dog chased the")

        self.assertEqual(("proposed", "squirrel"), (result.status, result.next_symbol))

    def test_world_model_conflict_is_reported_as_ambiguity(self):
        knowledge = self.model._load_default_knowledge()
        knowledge = copy.deepcopy(knowledge)
        knowledge["world_facts"].append({
            "predicate": "sits_on",
            "subject": "cat",
            "object": "cushion",
        })
        model = SymbolicLanguageContinuation(knowledge)

        result = model.continue_text("the cat sat on the")

        self.assertEqual("ambiguous", result.status)
        self.assertCountEqual(("cushion", "mat"), result.alternatives)

    def test_missing_world_fact_does_not_produce_a_guess(self):
        knowledge = copy.deepcopy(self.model._load_default_knowledge())
        knowledge["world_facts"] = []
        model = SymbolicLanguageContinuation(knowledge)

        result = model.continue_text("the cat sat on the")

        self.assertEqual("underdetermined", result.status)
        self.assertIsNone(result.next_symbol)

    def test_unknown_entity_is_not_interpreted(self):
        result = self.model.continue_text("the horse sat on the")

        self.assertEqual("underdetermined", result.status)
        self.assertIsNone(result.next_symbol)

    def test_known_complete_sentence_is_reported_as_complete(self):
        result = self.model.continue_text("the cat sat on the mat.")

        self.assertEqual("complete", result.status)
        self.assertEqual(1, len(result.derivations))

    def test_unknown_complete_sentence_is_not_claimed_as_supported(self):
        result = self.model.continue_text("the cat sat on the chair")

        self.assertEqual("underdetermined", result.status)

    def test_case_and_edge_punctuation_are_normalized(self):
        result = self.model.continue_text("The CAT sat on the")

        self.assertEqual(("proposed", "mat"), (result.status, result.next_symbol))

    def test_uses_a_declared_present_tense_lexical_entry(self):
        result = self.model.continue_text("the cat sits on the")

        self.assertEqual(("proposed", "mat"), (result.status, result.next_symbol))

    def test_generates_multiple_tokens_until_the_sentence_is_complete(self):
        result = self.model.generate_text("the cat sat")

        self.assertEqual("complete", result.status)
        self.assertEqual(("on", "the", "mat", "."), result.generated_symbols)

    def test_unique_grounded_referent_uses_the_definite_article(self):
        result = self.model.continue_text("the cat sat on")

        self.assertEqual(("proposed", "the"), (result.status, result.next_symbol))

    def test_a_supported_clause_continues_with_its_declared_sentence_ending(self):
        result = self.model.continue_text("the cat sat on the mat")

        self.assertEqual(("proposed", "."), (result.status, result.next_symbol))

    def test_article_selection_agrees_with_the_noun_initial_sound(self):
        invalid = self.model.continue_text("the cat sat on an")
        consonant_article = self.model.continue_text("the dog sat on a")
        vowel_article = self.model.continue_text("the dog sat on an")

        self.assertEqual("underdetermined", invalid.status)
        self.assertEqual(("proposed", "rug"), (consonant_article.status, consonant_article.next_symbol))
        self.assertEqual(("proposed", "ottoman"), (vowel_article.status, vowel_article.next_symbol))

    def test_an_is_valid_with_a_declared_vowel_onset_noun(self):
        result = self.model.continue_text("the dog sat on an ottoman.")

        self.assertEqual("complete", result.status)
        self.assertEqual(1, len(result.derivations))
    def test_ambiguous_prefix_retains_complete_candidate_sentences(self):
        result = self.model.generate_text("the cat")

        self.assertEqual("ambiguous", result.status)
        self.assertCountEqual(
            (
                ("sat", "on", "the", "mat", "."),
                ("sat", "on", "a", "mat", "."),
                ("sits", "on", "the", "mat", "."),
                ("sits", "on", "a", "mat", "."),
                ("chased", "the", "mouse", "."),
                ("chased", "a", "mouse", "."),
                ("chases", "the", "mouse", "."),
                ("chases", "a", "mouse", "."),
                ("is", "black", "."),
                ("is", "small", "."),
                ("is", "not", "white", "."),
                ("is", "in", "a", "house", "."),
                ("is", "in", "the", "house", "."),
            ),
            result.candidate_completions,
        )

    def test_candidates_include_the_common_prefix_generated_before_ambiguity(self):
        result = self.model.generate_text("the dog sat")

        self.assertEqual(("on",), result.generated_symbols)
        self.assertCountEqual(
            (
                ("on", "the", "rug", "."),
                ("on", "a", "rug", "."),
                ("on", "the", "ottoman", "."),
                ("on", "an", "ottoman", "."),
            ),
            result.candidate_completions,
        )

    def test_generation_from_meaning_realizes_a_grounded_past_clause(self):
        meaning = {
            "kind": "clause",
            "subject": {
                "kind": "entity",
                "value": "cat",
                "definiteness": "definite",
            },
            "verb_phrase": {
                "kind": "verb_phrase",
                "lemma": "sit",
                "tense": "past",
                "complement": {
                    "kind": "prepositional_phrase",
                    "relation": "on",
                    "object": {
                        "kind": "entity",
                        "value": "mat",
                        "definiteness": "definite",
                    },
                },
            },
            "ending": {
                "kind": "terminal_punctuation",
                "mark": ".",
                "sentence_type": "declarative",
            },
        }

        result = self.model.generate_from_meaning(meaning)

        self.assertEqual("complete", result.status)
        self.assertEqual(
            ("the", "cat", "sat", "on", "the", "mat", "."),
            result.generated_symbols,
        )
        self.assertEqual(("past",), tuple(item.tense for item in result.derivations))

    def test_generation_from_meaning_uses_lexical_features_and_noun_agreement(self):
        meaning = {
            "kind": "clause",
            "subject": {
                "kind": "entity",
                "value": "dog",
                "definiteness": "definite",
            },
            "verb_phrase": {
                "kind": "verb_phrase",
                "lemma": "sit",
                "tense": "past",
                "complement": {
                    "kind": "prepositional_phrase",
                    "relation": "on",
                    "object": {
                        "kind": "entity",
                        "value": "ottoman",
                        "definiteness": "indefinite",
                    },
                },
            },
            "ending": {
                "kind": "terminal_punctuation",
                "mark": ".",
                "sentence_type": "declarative",
            },
        }

        result = self.model.generate_from_meaning(meaning)

        self.assertEqual("complete", result.status)
        self.assertEqual(
            ("the", "dog", "sat", "on", "an", "ottoman", "."),
            result.generated_symbols,
        )

    def test_generation_from_meaning_does_not_invent_world_facts(self):
        meaning = {
            "kind": "clause",
            "subject": {
                "kind": "entity",
                "value": "cat",
                "definiteness": "definite",
            },
            "verb_phrase": {
                "kind": "verb_phrase",
                "lemma": "sit",
                "tense": "past",
                "complement": {
                    "kind": "prepositional_phrase",
                    "relation": "on",
                    "object": {
                        "kind": "entity",
                        "value": "chair",
                        "definiteness": "definite",
                    },
                },
            },
            "ending": {
                "kind": "terminal_punctuation",
                "mark": ".",
                "sentence_type": "declarative",
            },
        }

        realization = self.model.realize_meaning(meaning)
        self.assertEqual("complete", realization.status)
        self.assertEqual(
            ("the", "cat", "sat", "on", "the", "chair", "."),
            realization.generated_symbols,
        )
        self.assertEqual((), realization.derivations)

        result = self.model.generate_from_meaning(meaning)
        self.assertEqual("underdetermined", result.status)
        self.assertEqual((), result.generated_symbols)

    def test_generation_stops_at_ambiguity_without_choosing_an_alternative(self):
        result = self.model.generate_text("the cat")

        self.assertEqual("ambiguous", result.status)
        self.assertEqual((), result.generated_symbols)
        self.assertCountEqual(("chased", "chases", "is", "sat", "sits"), result.alternatives)

    def test_generation_completes_when_the_remaining_suffix_is_unambiguous(self):
        result = self.model.generate_text("the cat sat on the")

        self.assertEqual("complete", result.status)
        self.assertEqual(("mat", "."), result.generated_symbols)

    def test_token_limit_reports_that_more_generation_remains(self):
        result = self.model.generate_text("the cat sat", max_tokens=1)

        self.assertEqual("generation_limit", result.status)
        self.assertEqual(("on",), result.generated_symbols)

    def test_generation_rejects_an_invalid_token_limit(self):
        with self.assertRaises(ValueError):
            self.model.generate_text("the cat", max_tokens=0)

    def test_has_no_runtime_example_acquisition_api(self):
        self.assertFalse(hasattr(self.model, "observe"))
        self.assertFalse(hasattr(self.model, "learn"))
        self.assertFalse(hasattr(self.model, "train"))

    def test_rejects_non_text_prefix(self):
        with self.assertRaises(TypeError):
            self.model.continue_text(["the", "cat", "sat", "on", "the"])


    def test_parses_a_grammatical_sentence_without_a_matching_world_fact(self):
        parsed = self.model.parse_text("The cat sat on the rug.")

        self.assertEqual("complete", parsed.status)
        self.assertEqual(1, len(parsed.meanings))
        meaning = parsed.meanings[0]
        self.assertEqual("clause", meaning["kind"])
        self.assertEqual("cat", meaning["subject"]["value"])
        self.assertEqual("sit", meaning["verb_phrase"]["lemma"])
        self.assertEqual(
            "rug",
            meaning["verb_phrase"]["complement"]["object"]["value"],
        )
        self.assertEqual("unsupported", self.model.understand_text("The cat sat on the rug.").status)

    def test_parses_question_meaning_before_fact_resolution(self):
        parsed = self.model.parse_text("Where did the cat sit?")

        self.assertEqual("complete", parsed.status)
        self.assertEqual("wh_question", parsed.meanings[0]["kind"])
        self.assertEqual("prepositional_phrase", parsed.meanings[0]["query_frame"])

    def test_reports_unrecognized_text_separately_from_ungrounded_meaning(self):
        self.assertEqual("unrecognized", self.model.parse_text("blorp the cat.").status)
        self.assertEqual("complete", self.model.parse_text("The cat sat on the rug.").status)

    def test_parses_declared_dialogue_response_sentences(self):
        affirmative = self.model.parse_text("Yes.")
        uncertainty = self.model.parse_text("I don't know.")

        self.assertEqual("complete", affirmative.status)
        self.assertEqual("confirmation_response", affirmative.meanings[0]["kind"])
        self.assertEqual("affirmative", affirmative.meanings[0]["response"])
        self.assertEqual("complete", uncertainty.status)
        self.assertEqual("uncertainty_response", uncertainty.meanings[0]["kind"])
        self.assertEqual("know", uncertainty.meanings[0]["verb"])

    def test_parses_grammar_realized_ambiguity_and_comprehension_responses(self):
        ambiguity = self.model.parse_text("There is more than one possible answer.")
        comprehension = self.model.parse_text("I don't understand.")

        self.assertEqual("complete", ambiguity.status)
        self.assertEqual("ambiguity_response", ambiguity.meanings[0]["kind"])
        self.assertEqual("complete", comprehension.status)
        self.assertEqual("uncertainty_response", comprehension.meanings[0]["kind"])
        self.assertEqual("understand", comprehension.meanings[0]["verb"])

    def test_parses_a_negative_copular_adjective_clause(self):
        parsed = self.model.parse_text("The cat is not white.")

        self.assertEqual("complete", parsed.status)
        self.assertEqual("negative", parsed.meanings[0]["verb_phrase"]["polarity"])
        self.assertEqual("white", parsed.meanings[0]["verb_phrase"]["complement"]["value"])

    def test_parses_a_locative_copular_wh_question(self):
        parsed = self.model.parse_text("Where is the cat?")

        self.assertEqual("complete", parsed.status)
        self.assertEqual("wh_question", parsed.meanings[0]["kind"])
        self.assertEqual("prepositional_phrase", parsed.meanings[0]["query_frame"])
        self.assertEqual("be", parsed.meanings[0]["verb_phrase"]["lemma"])

    def test_locative_copular_clause_uses_the_shared_frame_grounder(self):
        result = self.model.understand_text("The cat is in the house.")

        self.assertEqual("complete", result.status)
        self.assertEqual("located_in", result.interpretations[0].derivation.predicate)

    def test_parses_a_copular_property_wh_question(self):
        parsed = self.model.parse_text("What color is the cat?")

        self.assertEqual("complete", parsed.status)
        self.assertEqual("wh_question", parsed.meanings[0]["kind"])
        self.assertEqual("adjective", parsed.meanings[0]["query_frame"])
        self.assertEqual("cat", parsed.meanings[0]["subject"]["value"])
        self.assertEqual("be", parsed.meanings[0]["verb_phrase"]["lemma"])

    def test_parses_and_realizes_a_conjoined_sentence(self):
        text = "The cat sat on the mat and the dog sat on the rug."
        parsed = self.model.parse_text(text)

        self.assertEqual("complete", parsed.status)
        self.assertEqual("logical_compound", parsed.meanings[0]["kind"])
        self.assertEqual(2, len(parsed.meanings[0]["operands"]))
        realized = self.model.realize_meaning(parsed.meanings[0])
        grounded = self.model.understand_text(text)
        generated = self.model.generate_from_meaning(parsed.meanings[0])
        expected = (
            "the", "cat", "sat", "on", "the", "mat", "and",
            "the", "dog", "sat", "on", "the", "rug", ".",
        )

        self.assertEqual("complete", realized.status)
        self.assertEqual(expected, realized.generated_symbols)
        self.assertEqual("complete", grounded.status)
        self.assertEqual(2, len(grounded.interpretations[0].derivations))
        self.assertEqual("complete", generated.status)
        self.assertEqual(expected, generated.generated_symbols)

    def test_conditional_meaning_can_be_realized_by_the_inverse_grammar(self):
        text = "If the cat sat on the mat, then the dog sat on the rug."
        parsed = self.model.parse_text(text)

        self.assertEqual("complete", parsed.status)
        realized = self.model.realize_meaning(parsed.meanings[0])

        self.assertEqual("complete", realized.status)
        self.assertEqual(
            ("if", "the", "cat", "sat", "on", "the", "mat", ",",
             "then", "the", "dog", "sat", "on", "the", "rug", "."),
            realized.generated_symbols,
        )

    def test_disjunction_generation_requires_only_one_supported_disjunct(self):
        text = "The cat sat on the mat or the cat sat on the chair."
        parsed = self.model.parse_text(text)

        self.assertEqual("complete", parsed.status)
        generated = self.model.generate_from_meaning(parsed.meanings[0])
        self.assertEqual("complete", generated.status)
        self.assertEqual(
            ("the", "cat", "sat", "on", "the", "mat", "or",
             "the", "cat", "sat", "on", "the", "chair", "."),
            generated.generated_symbols,
        )

    def test_grounded_reading_does_not_hide_an_unknown_ambiguous_reading(self):
        knowledge = self.model._load_default_knowledge()
        knowledge["lexicon"].append({
            "word": "cat",
            "category": "Noun",
            "meaning": {"entity": "dog", "initial_sound": "consonant"},
        })
        model = SymbolicLanguageContinuation(knowledge)
        parsed = model.parse_text("The cat sat on the mat.")

        self.assertEqual("ambiguous", parsed.status)
        generated = model.generate_from_meaning(parsed.meanings[0])
        self.assertEqual("underdetermined", generated.status)

    def test_unverified_conjunction_can_be_realized_but_not_grounded(self):
        parsed = self.model.parse_text(
            "The cat sat on the mat and the cat sat on the chair."
        )

        self.assertEqual("complete", parsed.status)
        realized = self.model.realize_meaning(parsed.meanings[0])
        grounded = self.model.generate_from_meaning(parsed.meanings[0])

        self.assertEqual("complete", realized.status)
        self.assertEqual("underdetermined", grounded.status)

    def test_conjunction_binds_more_tightly_than_disjunction(self):
        parsed = self.model.parse_text(
            "The cat sat on the mat and the dog sat on the rug or the bird sat on the branch."
        )

        self.assertEqual("complete", parsed.status)
        self.assertEqual("or", parsed.meanings[0]["operator"])
        self.assertEqual("and", parsed.meanings[0]["operands"][0]["operator"])

    def test_mixed_connective_meaning_round_trips_through_grounded_generation(self):
        text = (
            "The cat sat on the mat and the dog sat on the rug "
            "or the bird sat on the branch."
        )
        parsed = self.model.parse_text(text)

        self.assertEqual("complete", parsed.status)
        generated = self.model.generate_from_meaning(parsed.meanings[0])

        self.assertEqual("complete", generated.status)
        self.assertEqual(
            ("the", "cat", "sat", "on", "the", "mat", "and",
             "the", "dog", "sat", "on", "the", "rug", "or",
             "the", "bird", "sat", "on", "the", "branch", "."),
            generated.generated_symbols,
        )

    def test_disjunction_keeps_conjunction_as_its_right_operand(self):
        parsed = self.model.parse_text(
            "The cat sat on the mat or the dog sat on the rug and the bird sat on the branch."
        )

        self.assertEqual("complete", parsed.status)
        self.assertEqual("or", parsed.meanings[0]["operator"])
        self.assertEqual("and", parsed.meanings[0]["operands"][1]["operator"])

    def test_conjunction_parser_supports_right_recursive_three_clause_sentences(self):
        parsed = self.model.parse_text(
            "The cat sat on the mat and the dog sat on the rug and the cat chased the mouse."
        )

        self.assertEqual("complete", parsed.status)
        self.assertEqual("logical_compound", parsed.meanings[0]["kind"])
        self.assertEqual("logical_compound", parsed.meanings[0]["operands"][1]["kind"])

    def test_copular_adjective_clause_uses_the_same_verb_frame_grounding(self):
        positive = self.model.understand_text("The cat is black.")
        negative = self.model.understand_text("The cat is white.")
        parsed_question = self.model.parse_text("Is the cat black?")

        self.assertEqual("complete", positive.status)
        self.assertEqual("unsupported", negative.status)
        self.assertEqual("complete", parsed_question.status)
        self.assertEqual("yes_no_question", parsed_question.meanings[0]["kind"])
        self.assertEqual("be", parsed_question.meanings[0]["verb_phrase"]["lemma"])

    def test_copular_property_meaning_uses_the_shared_realizer_without_world_support(self):
        parsed = self.model.parse_text("The cat is blue.")
        realization = self.model.realize_meaning(parsed.meanings[0])
        grounded = self.model.generate_from_meaning(parsed.meanings[0])

        self.assertEqual("complete", parsed.status)
        self.assertEqual("complete", realization.status)
        self.assertEqual(("the", "cat", "is", "blue", "."), realization.generated_symbols)
        self.assertEqual("underdetermined", grounded.status)

    def test_parses_a_compositional_negative_declarative_clause(self):
        parsed = self.model.parse_text("The cat did not sit on the rug.")

        self.assertEqual("complete", parsed.status)
        meaning = parsed.meanings[0]
        self.assertEqual("clause", meaning["kind"])
        self.assertEqual("negative", meaning["verb_phrase"]["polarity"])
        self.assertEqual("cat", meaning["subject"]["value"])
        self.assertEqual("rug", meaning["verb_phrase"]["complement"]["object"]["value"])

    def test_understands_a_grounded_sentence_compositionally(self):
        result = self.model.understand_text("The cat sat on the mat.")

        self.assertEqual("complete", result.status)
        self.assertEqual(1, len(result.interpretations))
        interpretation = result.interpretations[0]
        self.assertEqual("clause", interpretation.meaning["kind"])
        self.assertEqual("cat", interpretation.meaning["subject"]["value"])
        self.assertEqual("sit", interpretation.meaning["verb_phrase"]["lemma"])
        self.assertEqual("past", interpretation.meaning["verb_phrase"]["tense"])
        self.assertEqual(
            "mat",
            interpretation.meaning["verb_phrase"]["complement"]["object"]["value"],
        )
        self.assertEqual("sits_on", interpretation.derivation.predicate)

    def test_understands_a_grounded_transitive_sentence(self):
        result = self.model.understand_text("The cat chased the mouse.")

        self.assertEqual("complete", result.status)
        self.assertEqual("chases", result.interpretations[0].derivation.predicate)
        self.assertEqual("mouse", result.interpretations[0].derivation.object)

    def test_does_not_claim_to_understand_unknown_or_unsupported_sentences(self):
        unknown = self.model.understand_text("The horse sat on the mat.")
        unsupported = self.model.understand_text("The cat sat on the chair.")
        malformed = self.model.understand_text("cat the mat sat.")

        self.assertEqual("unrecognized", unknown.status)
        self.assertEqual("unsupported", unsupported.status)
        self.assertEqual("unrecognized", malformed.status)


    def test_negative_clause_requires_an_explicit_negative_fact(self):
        knowledge = self.model._load_default_knowledge()
        knowledge["world_negative_facts"] = [
            {"predicate": "sits_on", "subject": "cat", "object": "rug"}
        ]
        model = SymbolicLanguageContinuation(knowledge)

        supported = model.understand_text("The cat did not sit on the rug.")
        unsupported = model.understand_text("The cat did not sit on the mat.")

        self.assertEqual("complete", supported.status)
        self.assertEqual("unsupported", unsupported.status)

    def test_understands_a_grounded_yes_no_question(self):
        result = self.model.understand_text("Did the cat sit on the mat?")

        self.assertEqual("complete", result.status)
        interpretation = result.interpretations[0]
        self.assertEqual("yes_no_question", interpretation.meaning["kind"])
        self.assertEqual("cat", interpretation.meaning["subject"]["value"])
        self.assertEqual("sit", interpretation.meaning["verb_phrase"]["lemma"])
        self.assertEqual("past", interpretation.meaning["verb_phrase"]["tense"])
        self.assertEqual("mat", interpretation.derivation.object)

    def test_does_not_ground_a_yes_no_question_without_a_matching_fact(self):
        result = self.model.understand_text("Did the cat sit on the rug?")

        self.assertEqual("unsupported", result.status)


    def test_question_resolution_uses_declarative_templates_for_new_verb_frames(self):
        knowledge = self.model._load_default_knowledge()
        knowledge["lexicon"].extend([
            {
                "word": "carried",
                "category": "Verb",
                "meaning": {"lemma": "carry", "tense": "past"},
            },
            {
                "word": "carry",
                "category": "BaseVerb",
                "meaning": {"lemma": "carry", "tense": "base"},
            },
        ])
        knowledge["verb_frames"].append({
            "verb": "carry",
            "complement_kind": "direct_object",
            "predicate": "carries",
            "answer_template": {
                "kind": "direct_object",
                "object": {
                    "kind": "entity",
                    "value": {"slot": "object"},
                    "definiteness": "definite",
                },
            },
        })
        knowledge["world_facts"].append({
            "predicate": "carries",
            "subject": "cat",
            "object": "mouse",
        })
        model = SymbolicLanguageContinuation(knowledge)

        result = model.answer_question("What did the cat carry?")

        self.assertEqual("complete", result.status)
        self.assertEqual(("The cat carried the mouse.",), result.answers)

    def test_resolves_where_question_through_the_unknown_object_slot(self):
        result = self.model.answer_question("Where did the cat sit?")

        self.assertEqual("complete", result.status)
        self.assertEqual(("The cat sat on the mat.",), result.answers)

    def test_resolves_who_question_through_a_direct_object_frame(self):
        result = self.model.answer_question("Who did the cat chase?")

        self.assertEqual("complete", result.status)
        self.assertEqual(("The cat chased the mouse.",), result.answers)

    def test_preserves_multiple_bindings_instead_of_choosing_one(self):
        result = self.model.answer_question("Where did the dog sit?")

        self.assertEqual("ambiguous", result.status)
        self.assertCountEqual(
            ("The dog sat on the ottoman.", "The dog sat on the rug."),
            result.answers,
        )

    def test_unknown_wh_question_does_not_invent_a_binding(self):
        result = self.model.answer_question("Where did the horse sit?")

        self.assertEqual("unknown", result.status)

    def test_non_wh_text_is_not_claimed_as_a_wh_question(self):
        self.assertIsNone(self.model.answer_question("The cat sat on the mat."))


if __name__ == "__main__":
    unittest.main()
