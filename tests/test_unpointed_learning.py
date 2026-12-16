import unittest

from symbolic_sequence import (
    EntityState,
    Scene,
    UnpointedSequenceDialogue,
)


def make_scene(first_id, second_id, first_position="0", second_position="0"):
    return Scene.create(
        EntityState.create(first_id, position=first_position),
        EntityState.create(second_id, position=second_position),
    )


def examples(word="daxes"):
    first_before = make_scene("mira", "box")
    first_after = make_scene("mira", "box", second_position="1")
    second_before = make_scene("theo", "crate")
    second_after = make_scene("theo", "crate", second_position="1")
    return (
        (f"Mira {word} the box", first_before, first_after),
        (f"Theo {word} the crate", second_before, second_after),
    )


def train_default(dialogue):
    first, second = examples()
    dialogue.teach(*first)
    dialogue.teach(*second)
    dialogue.answer(False)
    dialogue.answer(True)
    dialogue.answer(True)
    question, construction = dialogue.answer(True)
    return question, construction


class UnpointedLearningTests(unittest.TestCase):
    def test_discovers_changed_participant_without_token_pointing(self):
        dialogue = UnpointedSequenceDialogue()
        first, second = examples()

        self.assertIsNone(dialogue.teach(*first))
        question = dialogue.teach(*second)

        self.assertEqual(question.kind, "participant-first")
        self.assertEqual(question.token_index, 0)
        self.assertEqual(question.word, "mira")
        self.assertIn("first example", question.text)

        question, construction = dialogue.answer(False)
        self.assertEqual(question.kind, "participant-first")
        self.assertEqual(question.token_index, 3)
        self.assertEqual(question.word, "box")

        question, construction = dialogue.answer(True)
        self.assertEqual(question.kind, "participant-second")
        self.assertEqual(question.token_index, 3)
        self.assertEqual(question.word, "crate")

        question, construction = dialogue.answer(True)
        self.assertEqual(question.kind, "change")
        self.assertEqual(question.token_index, 1)
        self.assertEqual(question.word, "daxes")

        question, construction = dialogue.answer(True)
        self.assertIsNone(question)
        self.assertIsNotNone(construction)
        self.assertEqual(construction.participant_positions, (0, 3))
        self.assertEqual(construction.changed_participant, 1)
        self.assertEqual(construction.change_word, "daxes")
        self.assertEqual(construction.changed_properties, ("position",))

    def test_held_out_sentence_generalizes_without_pointing(self):
        dialogue = UnpointedSequenceDialogue()
        _, construction = train_default(dialogue)
        self.assertIsNotNone(construction)

        before = make_scene("lina", "chest")
        after = make_scene("lina", "chest", second_position="1")
        interpretation = dialogue.interpret(
            "Lina daxes the chest",
            before,
            after,
        )

        self.assertIsNotNone(interpretation)
        self.assertEqual(interpretation.change_word, "daxes")
        self.assertEqual(interpretation.changed_token_index, 3)
        self.assertEqual(interpretation.changed_entity_id, "chest")
        self.assertEqual(interpretation.changed_properties, ("position",))

    def test_can_learn_a_different_changed_participant_slot(self):
        dialogue = UnpointedSequenceDialogue()
        first_before = make_scene("mira", "box")
        first_after = make_scene("mira", "box", first_position="1")
        second_before = make_scene("theo", "crate")
        second_after = make_scene("theo", "crate", first_position="1")

        dialogue.teach("Mira daxes the box", first_before, first_after)
        question = dialogue.teach("Theo daxes the crate", second_before, second_after)

        self.assertEqual(question.kind, "participant-first")
        self.assertEqual(question.word, "mira")
        question, _ = dialogue.answer(True)
        self.assertEqual(question.kind, "participant-second")
        self.assertEqual(question.word, "theo")
        question, _ = dialogue.answer(True)
        self.assertEqual(question.kind, "change")
        _, construction = dialogue.answer(True)
        self.assertEqual(construction.changed_participant, 0)

    def test_rejecting_second_example_mapping_moves_to_next_candidate(self):
        dialogue = UnpointedSequenceDialogue()
        first, second = examples()
        dialogue.teach(*first)
        question = dialogue.teach(*second)
        self.assertEqual(question.word, "mira")

        question, _ = dialogue.answer(True)
        self.assertEqual(question.word, "theo")

        question, _ = dialogue.answer(False)
        self.assertEqual(question.kind, "participant-first")
        self.assertEqual(question.word, "box")

        question, _ = dialogue.answer(True)
        self.assertEqual(question.kind, "participant-second")
        self.assertEqual(question.word, "crate")

        question, _ = dialogue.answer(True)
        self.assertEqual(question.kind, "change")
        self.assertEqual(question.word, "daxes")

    def test_all_rejected_participant_candidates_leave_learner_uncertain(self):
        dialogue = UnpointedSequenceDialogue()
        first, second = examples()

        dialogue.teach(*first)
        question = dialogue.teach(*second)
        self.assertEqual(question.word, "mira")

        question, _ = dialogue.answer(False)
        self.assertEqual(question.word, "box")
        question, construction = dialogue.answer(False)

        self.assertIsNone(question)
        self.assertIsNone(construction)
        self.assertIsNone(dialogue.learner.construction)
        self.assertTrue(dialogue.learner.has_example)

    def test_no_answer_advances_through_change_word_candidates(self):
        dialogue = UnpointedSequenceDialogue()
        first, second = examples()

        dialogue.teach(*first)
        dialogue.teach(*second)
        dialogue.answer(False)
        dialogue.answer(True)
        dialogue.answer(True)
        question, construction = dialogue.answer(False)

        self.assertEqual(question.kind, "change")
        self.assertEqual(question.word, "the")
        question, construction = dialogue.answer(False)

        self.assertIsNone(question)
        self.assertIsNone(construction)

    def test_rejects_scene_with_more_entities_than_varying_word_positions(self):
        dialogue = UnpointedSequenceDialogue()
        first_before = Scene.create(
            EntityState.create("mira", position="0"),
            EntityState.create("box", position="0"),
            EntityState.create("table", position="0"),
        )
        first_after = Scene.create(
            EntityState.create("mira", position="0"),
            EntityState.create("box", position="1"),
            EntityState.create("table", position="0"),
        )
        second_before = Scene.create(
            EntityState.create("theo", position="0"),
            EntityState.create("crate", position="0"),
            EntityState.create("shelf", position="0"),
        )
        second_after = Scene.create(
            EntityState.create("theo", position="0"),
            EntityState.create("crate", position="1"),
            EntityState.create("shelf", position="0"),
        )

        self.assertIsNone(dialogue.teach(
            "Mira daxes the box", first_before, first_after
        ))
        self.assertIsNone(dialogue.teach(
            "Theo daxes the crate", second_before, second_after
        ))
        self.assertIsNone(dialogue.learner.construction)

    def test_rejects_multiple_changes(self):
        dialogue = UnpointedSequenceDialogue()
        first_before = make_scene("mira", "box")
        first_after = make_scene(
            "mira", "box", first_position="1", second_position="1"
        )
        second_before = make_scene("theo", "crate")
        second_after = make_scene(
            "theo", "crate", first_position="1", second_position="1"
        )

        dialogue.teach("Mira daxes the box", first_before, first_after)
        self.assertIsNone(dialogue.teach("Theo daxes the crate", second_before, second_after))
        self.assertIsNone(dialogue.learner.construction)

    def test_rejects_a_different_property_on_held_out_scene(self):
        dialogue = UnpointedSequenceDialogue()
        _, construction = train_default(dialogue)
        self.assertIsNotNone(construction)

        before = Scene.create(
            EntityState.create("lina", position="0", color="red"),
            EntityState.create("chest", position="0", color="brown"),
        )
        after = Scene.create(
            EntityState.create("lina", position="0", color="red"),
            EntityState.create("chest", position="0", color="blue"),
        )
        self.assertIsNone(dialogue.interpret("Lina daxes the chest", before, after))

    def test_rejects_different_surface_pattern(self):
        dialogue = UnpointedSequenceDialogue()
        _, construction = train_default(dialogue)
        self.assertIsNotNone(construction)

        before = make_scene("lina", "chest")
        after = make_scene("lina", "chest", second_position="1")
        self.assertIsNone(dialogue.interpret("Lina daxes chest", before, after))

    def test_dialogue_stream_has_no_pointing_turn(self):
        dialogue = UnpointedSequenceDialogue()
        first, second = examples()
        dialogue.teach(*first)
        dialogue.teach(*second)
        dialogue.answer(False)
        dialogue.answer(True)
        dialogue.answer(True)
        dialogue.answer(True)

        values = dialogue.stream.values()
        self.assertIn("<user>", values)
        self.assertIn("<world>", values)
        self.assertIn("<assistant>", values)
        self.assertNotIn("<pointing>", values)
        self.assertIn("Mira", values)
        self.assertIn("box", values)
        self.assertIn("crate", values)
        self.assertIn("daxes", values)

    def test_answer_without_question_does_not_change_stream(self):
        dialogue = UnpointedSequenceDialogue()
        with self.assertRaises(RuntimeError):
            dialogue.answer(True)
        self.assertEqual(len(dialogue.stream), 0)

    def test_cannot_teach_while_a_question_is_pending(self):
        dialogue = UnpointedSequenceDialogue()
        first, second = examples()
        dialogue.teach(*first)
        dialogue.teach(*second)
        stream_length = len(dialogue.stream)

        with self.assertRaises(RuntimeError):
            dialogue.teach(*first)

        self.assertEqual(len(dialogue.stream), stream_length)

    def test_word_vocabulary_is_not_predefined(self):
        dialogue = UnpointedSequenceDialogue()
        first, second = examples("frobnicates")
        dialogue.teach(*first)
        question = dialogue.teach(*second)

        self.assertEqual(question.kind, "participant-first")
        dialogue.answer(False)
        question, _ = dialogue.answer(True)
        self.assertEqual(question.kind, "participant-second")
        question, _ = dialogue.answer(True)
        self.assertEqual(question.word, "frobnicates")
        _, construction = dialogue.answer(True)
        self.assertEqual(construction.change_word, "frobnicates")


if __name__ == "__main__":
    unittest.main()
