import unittest

from symbolic_sequence import EntityState, Scene
from symbolic_sequence.grounded_language import GroundedPhraseLearner, PhraseHypothesis


def scene(position):
    return Scene.create(
        EntityState.create("Mira", position=position),
        EntityState.create("box", color="blue"),
    )


class GroundedPhraseLearnerTests(unittest.TestCase):
    def test_learns_a_phrase_and_reuses_it_with_a_new_entity(self):
        learner = GroundedPhraseLearner()

        self.assertIsNone(learner.observe(
            "Mira daxes the box",
            scene("left"),
            scene("right"),
        ))

        question = learner.observe(
            "Mira daxes the lamp",
            Scene.create(
                EntityState.create("Mira", position="left"),
                EntityState.create("lamp", color="red"),
            ),
            Scene.create(
                EntityState.create("Mira", position="right"),
                EntityState.create("lamp", color="red"),
            ),
        )
        self.assertIsNotNone(question)
        self.assertEqual(question.hypothesis, PhraseHypothesis("daxes", ("position",)))
        learned = learner.answer(True)
        self.assertEqual(learned, PhraseHypothesis("daxes", ("position",)))

        held_out_before = Scene.create(
            EntityState.create("Leo", position="left"),
            EntityState.create("crate", color="green"),
        )
        held_out_after = Scene.create(
            EntityState.create("Leo", position="right"),
            EntityState.create("crate", color="green"),
        )
        result = learner.interpret(
            "Beside the door, Leo daxes the crate.",
            held_out_before,
            held_out_after,
        )
        self.assertIsNotNone(result)
        self.assertEqual(result.entity, "Leo")
        self.assertEqual(result.phrase, "daxes")

    def test_rejects_candidate_and_does_not_claim_understanding(self):
        learner = GroundedPhraseLearner()
        learner.observe("Mira daxes box", scene("left"), scene("right"))
        question = learner.observe(
            "Mira daxes lamp",
            Scene.create(
                EntityState.create("Mira", position="left"),
                EntityState.create("lamp", color="red"),
            ),
            Scene.create(
                EntityState.create("Mira", position="right"),
                EntityState.create("lamp", color="red"),
            ),
        )
        self.assertEqual(question.hypothesis.phrase, "daxes")
        self.assertIsNone(learner.answer(False))
        self.assertEqual(learner.knowledge, [])

    def test_does_not_interpret_without_a_matching_grounded_change(self):
        learner = GroundedPhraseLearner()
        learner.observe("Mira daxes box", scene("left"), scene("right"))
        question = learner.observe(
            "Mira daxes lamp",
            Scene.create(
                EntityState.create("Mira", position="left"),
                EntityState.create("lamp", color="red"),
            ),
            Scene.create(
                EntityState.create("Mira", position="right"),
                EntityState.create("lamp", color="red"),
            ),
        )
        learner.answer(True)
        unchanged = Scene.create(
            EntityState.create("Leo", position="left"),
            EntityState.create("crate", color="green"),
        )
        self.assertIsNone(learner.interpret(
            "Leo daxes the crate",
            unchanged,
            unchanged,
        ))

    def test_requires_changed_entity_to_be_mentioned(self):
        learner = GroundedPhraseLearner()
        learner.observe("Mira daxes box", scene("left"), scene("right"))
        question = learner.observe(
            "Mira daxes lamp",
            Scene.create(
                EntityState.create("Mira", position="left"),
                EntityState.create("lamp", color="red"),
            ),
            Scene.create(
                EntityState.create("Mira", position="right"),
                EntityState.create("lamp", color="red"),
            ),
        )
        learner.answer(True)
        before = Scene.create(
            EntityState.create("Leo", position="left"),
            EntityState.create("crate", color="green"),
        )
        after = Scene.create(
            EntityState.create("Leo", position="left"),
            EntityState.create("crate", color="yellow"),
        )
        self.assertIsNone(learner.interpret("Leo daxes the crate", before, after))


if __name__ == "__main__":
    unittest.main()
