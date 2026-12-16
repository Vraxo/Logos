import unittest

from chat import _render_dialogue_plan
from symbolic_sequence import DialoguePlanner, SymbolicLanguageContinuation


class DialoguePresentationTests(unittest.TestCase):
    def test_supported_declarative_turns_are_not_echoed_as_yes(self):
        language = SymbolicLanguageContinuation()
        dialogue = DialoguePlanner(language)

        first = dialogue.plan("The cat sat on the mat.")
        second = dialogue.plan("The cat is black.")

        self.assertEqual("", _render_dialogue_plan(first, language))
        self.assertEqual("", _render_dialogue_plan(second, language))

    def test_follow_up_questions_still_receive_answers_after_silent_assertions(self):
        language = SymbolicLanguageContinuation()
        dialogue = DialoguePlanner(language)

        first = dialogue.plan("The cat sat on the mat.")
        second = dialogue.plan("The cat is black.")
        location = dialogue.plan("Where did it sit?")
        color = dialogue.plan("What color is it?")

        self.assertEqual("", _render_dialogue_plan(first, language))
        self.assertEqual("", _render_dialogue_plan(second, language))
        self.assertEqual("The cat sat on the mat.", _render_dialogue_plan(location, language))
        self.assertEqual("The cat is black.", _render_dialogue_plan(color, language))


if __name__ == "__main__":
    unittest.main()
