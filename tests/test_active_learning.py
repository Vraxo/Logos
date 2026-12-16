import unittest

from symbolic_sequence import SequenceDialogue
from symbolic_sequence.learning import ActiveLanguageLearner
from symbolic_sequence.world import EntityState, Observation, Scene


def make_scene(first_id, second_id, first_position="0", second_position="0"):
    return Scene.create(
        EntityState.create(first_id, position=first_position),
        EntityState.create(second_id, position=second_position),
    )


def teachable_examples(word="daxes"):
    first_before = make_scene("mira", "box")
    first_after = make_scene("mira", "box", second_position="1")
    second_before = make_scene("theo", "crate")
    second_after = make_scene("theo", "crate", second_position="1")

    return (
        Observation.create(
            f"Mira {word} the box",
            first_before,
            first_after,
            {0: "mira", 3: "box"},
        ),
        Observation.create(
            f"Theo {word} the crate",
            second_before,
            second_after,
            {0: "theo", 3: "crate"},
        ),
    )


class ActiveLanguageLearningTests(unittest.TestCase):
    def test_learner_proposes_word_and_learns_from_yes(self):
        dialogue = SequenceDialogue()
        first, second = teachable_examples()

        self.assertIsNone(dialogue.teach(
            first.utterance, first.before, first.after, first.referent_map()
        ))
        question = dialogue.teach(
            second.utterance, second.before, second.after, second.referent_map()
        )

        self.assertIsNotNone(question)
        self.assertEqual(question.word, "daxes")
        self.assertEqual(question.token_index, 1)
        self.assertIn("daxes", question.text)

        next_question, construction = dialogue.answer(True)

        self.assertIsNone(next_question)
        self.assertIsNotNone(construction)
        self.assertEqual(construction.change_word, "daxes")
        self.assertEqual(construction.participant_positions, (0, 3))
        self.assertEqual(construction.changed_participant, 1)
        self.assertEqual(construction.changed_properties, ("position",))

    def test_no_answer_rejects_one_candidate_and_asks_about_the_next(self):
        dialogue = SequenceDialogue()
        first_before = make_scene("mira", "box")
        first_after = make_scene("mira", "box", second_position="1")
        second_before = make_scene("theo", "crate")
        second_after = make_scene("theo", "crate", second_position="1")

        dialogue.teach(
            "Mira swiftly daxes the box",
            first_before,
            first_after,
            {0: "mira", 4: "box"},
        )
        question = dialogue.teach(
            "Theo swiftly daxes the crate",
            second_before,
            second_after,
            {0: "theo", 4: "crate"},
        )

        self.assertEqual(question.word, "swiftly")
        next_question, construction = dialogue.answer(False)

        self.assertIsNone(construction)
        self.assertEqual(next_question.word, "daxes")
        _, construction = dialogue.answer(True)
        self.assertEqual(construction.change_word, "daxes")

    def test_held_out_sentence_generalizes_to_new_entity_words(self):
        dialogue = SequenceDialogue()
        first, second = teachable_examples()
        dialogue.teach(first.utterance, first.before, first.after, first.referent_map())
        dialogue.teach(second.utterance, second.before, second.after, second.referent_map())
        dialogue.answer(True)

        before = make_scene("lina", "chest")
        after = make_scene("lina", "chest", second_position="1")
        interpretation = dialogue.interpret(
            "Lina daxes the chest",
            before,
            after,
            {0: "lina", 3: "chest"},
        )

        self.assertIsNotNone(interpretation)
        self.assertEqual(interpretation.participants, ("lina", "chest"))
        self.assertEqual(interpretation.changed_participant, 1)
        self.assertEqual(interpretation.changed_properties, ("position",))

    def test_rejects_sentence_when_the_wrong_entity_changes(self):
        learner = self._trained_learner()
        before = make_scene("lina", "chest")
        after = make_scene("lina", "chest", first_position="1")

        observation = Observation.create(
            "Lina daxes the chest",
            before,
            after,
            {0: "lina", 3: "chest"},
        )

        self.assertIsNone(learner.interpret(observation))

    def test_rejects_a_different_observed_property(self):
        learner = self._trained_learner()
        before = Scene.create(
            EntityState.create("lina", position="0", color="red"),
            EntityState.create("chest", position="0", color="brown"),
        )
        after = Scene.create(
            EntityState.create("lina", position="0", color="red"),
            EntityState.create("chest", position="0", color="blue"),
        )
        observation = Observation.create(
            "Lina daxes the chest",
            before,
            after,
            {0: "lina", 3: "chest"},
        )

        self.assertIsNone(learner.interpret(observation))

    def test_rejects_a_different_surface_construction(self):
        learner = self._trained_learner()
        before = make_scene("lina", "chest")
        after = make_scene("lina", "chest", second_position="1")
        observation = Observation.create(
            "Lina daxes chest",
            before,
            after,
            {0: "lina", 2: "chest"},
        )

        self.assertIsNone(learner.interpret(observation))

    def test_word_vocabulary_is_not_predefined(self):
        learner = ActiveLanguageLearner()
        first, second = teachable_examples("frobnicates")
        self.assertIsNone(learner.observe(first))
        question = learner.observe(second)

        self.assertEqual(question.word, "frobnicates")
        _, construction = learner.answer(True)
        self.assertEqual(construction.change_word, "frobnicates")

    def test_multiple_changes_do_not_induce_a_construction(self):
        learner = ActiveLanguageLearner()
        first_before = make_scene("mira", "box")
        first_after = make_scene("mira", "box", first_position="1", second_position="1")
        second_before = make_scene("theo", "crate")
        second_after = make_scene("theo", "crate", first_position="1", second_position="1")
        first = Observation.create(
            "Mira daxes the box",
            first_before,
            first_after,
            {0: "mira", 3: "box"},
        )
        second = Observation.create(
            "Theo daxes the crate",
            second_before,
            second_after,
            {0: "theo", 3: "crate"},
        )

        self.assertIsNone(learner.observe(first))
        self.assertIsNone(learner.observe(second))
        self.assertIsNone(learner.construction)

    def test_all_rejected_candidates_leave_the_learner_uncertain(self):
        learner = ActiveLanguageLearner()
        first_before = make_scene("mira", "box")
        first_after = make_scene("mira", "box", second_position="1")
        second_before = make_scene("theo", "crate")
        second_after = make_scene("theo", "crate", second_position="1")
        first = Observation.create(
            "Mira swiftly daxes the box",
            first_before,
            first_after,
            {0: "mira", 4: "box"},
        )
        second = Observation.create(
            "Theo swiftly daxes the crate",
            second_before,
            second_after,
            {0: "theo", 4: "crate"},
        )

        learner.observe(first)
        self.assertEqual(learner.observe(second).word, "swiftly")
        question, construction = learner.answer(False)
        self.assertEqual(question.word, "daxes")
        question, construction = learner.answer(False)
        self.assertEqual(question.word, "the")
        question, construction = learner.answer(False)

        self.assertIsNone(question)
        self.assertIsNone(construction)
        self.assertIsNone(learner.construction)

    def test_full_learning_dialogue_is_one_uniform_sequence(self):
        dialogue = SequenceDialogue()
        first, second = teachable_examples()
        dialogue.teach(first.utterance, first.before, first.after, first.referent_map())
        dialogue.teach(second.utterance, second.before, second.after, second.referent_map())
        dialogue.answer(True)

        values = dialogue.stream.values()
        self.assertIn("<user>", values)
        self.assertIn("<world>", values)
        self.assertIn("<pointing>", values)
        self.assertIn("<assistant>", values)
        self.assertIn("yes", values)
        self.assertIn("daxes", values)
        self.assertGreaterEqual(values.count("</turn>"), 10)

    def test_answer_without_question_is_rejected(self):
        dialogue = SequenceDialogue()
        with self.assertRaises(RuntimeError):
            dialogue.answer(True)
        self.assertEqual(len(dialogue.stream), 0)

    def test_cannot_teach_while_a_word_question_is_pending(self):
        dialogue = SequenceDialogue()
        first, second = teachable_examples()
        dialogue.teach(first.utterance, first.before, first.after, first.referent_map())
        dialogue.teach(second.utterance, second.before, second.after, second.referent_map())
        stream_length = len(dialogue.stream)

        with self.assertRaises(RuntimeError):
            dialogue.teach(first.utterance, first.before, first.after, first.referent_map())

        self.assertEqual(len(dialogue.stream), stream_length)

    def _trained_learner(self):
        learner = ActiveLanguageLearner()
        first, second = teachable_examples()
        learner.observe(first)
        learner.observe(second)
        learner.answer(True)
        return learner


if __name__ == "__main__":
    unittest.main()
