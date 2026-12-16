import unittest

from chat import run_chat


class InteractiveChatTests(unittest.TestCase):
    def run_script(self, lines, *, color=False):
        remaining = iter(lines)
        output = []
        prompts = []

        def read(prompt):
            prompts.append(prompt)
            return next(remaining)

        run_chat(read, output.append, color=color)
        return output, prompts

    def test_general_rule_can_be_taught_and_reused(self):
        output, _ = self.run_script([
            "+ parent(Mira, Leo)",
            "+ parent(Leo, Ada)",
            ":rule grandparent(?x, ?z) <- parent(?x, ?y), parent(?y, ?z)",
            "? grandparent(Mira, ?who)",
            "? grandparent(Leo, ?who)",
            ":quit",
        ])
        self.assertIn("Rule added.", output)
        self.assertIn("?who = Ada", output)
        self.assertIn("I don't know.", output)

    def test_multiple_solutions_are_reported(self):
        output, _ = self.run_script([
            "+ owns(Mira, bicycle)",
            "+ owns(Mira, scooter)",
            "? owns(Mira, ?thing)",
            ":quit",
        ])
        self.assertIn("?thing = bicycle; ?thing = scooter", output)

    def test_facts_rules_and_stream_are_inspectable(self):
        output, _ = self.run_script([
            "+ parent(Mira, Leo)",
            ":rule child(?x, ?y) <- parent(?y, ?x)",
            ":facts",
            ":rules",
            ":status",
            ":stream",
            ":quit",
        ])
        self.assertIn("parent(Mira, Leo)", output)
        self.assertIn("child(?x, ?y) <- parent(?y, ?x)", output)
        self.assertIn("Facts: 11", output)
        self.assertIn("Rules: 1", output)
        self.assertIn("Language knowledge: static", output)
        stream_lines = [line for line in output if line[:4].isdigit() and line[4:5] == " "]
        self.assertTrue(any(line.endswith(" <user>") for line in stream_lines))
        self.assertTrue(any(line.endswith(" <assistant>") for line in stream_lines))

    def test_retraction_updates_queries(self):
        output, _ = self.run_script([
            "+ owns(Mira, bicycle)",
            "- owns(Mira, bicycle)",
            "? owns(Mira, ?thing)",
            ":quit",
        ])
        self.assertIn("Fact retracted.", output)
        self.assertIn("I don't know.", output)

    def test_startup_guidance_matches_plain_text_turn_behavior(self):
        output, _ = self.run_script([":quit"])

        self.assertIn(
            "Plain text is interpreted as a user turn; use :continue for explicit prefix continuation.",
            output,
        )

    def test_plain_text_is_interpreted_as_a_user_turn_not_a_generation_prefix(self):
        output, _ = self.run_script(["The cat sat on the mat.", ":quit"])

        self.assertNotIn("Yes.", output)
        self.assertNotIn("Possible continuations:", output)

    def test_unknown_plain_text_claim_is_not_completed_as_if_it_were_assistant_text(self):
        output, _ = self.run_script(["The cat sat on the rug.", ":quit"])

        self.assertIn("I don't know.", output)
        self.assertNotIn("Possible continuations:", output)

    def test_prefix_continuation_is_an_explicit_operation(self):
        output, _ = self.run_script([":continue the cat sat", ":quit"])

        self.assertIn("on the mat.", output)

    def test_explicit_prefix_continuation_preserves_ambiguity(self):
        output, _ = self.run_script([":continue the dog sat", ":quit"])

        response = "\n".join(output)
        self.assertIn("Possible continuations:", response)
        self.assertIn("- on the rug.", response)
        self.assertIn("- on an ottoman.", response)
        self.assertNotIn("ambiguous", response)

    def test_unrecognized_plain_text_gets_a_user_facing_response(self):
        output, _ = self.run_script(["hi", ":quit"])

        self.assertIn("I don't understand.", output)
        self.assertFalse(any("unrecognized" in line for line in output))

    def test_plain_language_turns_are_retained_in_the_shared_stream(self):
        output, _ = self.run_script(["The cat sat on the mat.", ":stream", ":quit"])

        stream_values = [
            line[5:]
            for line in output
            if len(line) >= 5 and line[:4].isdigit() and line[4] == " "
        ]
        self.assertEqual(
            ["<user>", "The", "cat", "sat", "on", "the", "mat.", "</turn>"],
            stream_values,
        )
        self.assertNotIn("<assistant>", stream_values)

    def test_repl_resolves_a_pronoun_in_a_follow_up_turn(self):
        output, _ = self.run_script([
            "The cat sat on the mat.",
            "Where did it sit?",
            ":quit",
        ])

        self.assertIn("The cat sat on the mat.", output)

    def test_repl_answers_a_compound_statement(self):
        output, _ = self.run_script([
            "The cat sat on the mat and the dog sat on the rug.",
            ":quit",
        ])

        self.assertNotIn("Yes.", output)

    def test_repl_uses_the_final_conjunct_as_the_follow_up_referent(self):
        output, _ = self.run_script([
            "The cat sat on the mat and the dog sat on the rug.",
            "Who did it chase?",
            ":quit",
        ])

        self.assertIn("The dog chased the squirrel.", output)

    def test_repl_resolves_a_pronoun_inside_a_compound_turn(self):
        output, _ = self.run_script([
            "The cat sat on the mat and the dog sat on the rug and it chased the squirrel.",
            ":quit",
        ])

        self.assertNotIn("Yes.", output)
        self.assertNotIn("There is more than one possible answer.", output)

    def test_repl_answers_a_supported_disjunction(self):
        output, _ = self.run_script([
            "The cat sat on the mat or the dog sat on the chair.",
            ":quit",
        ])

        self.assertNotIn("Yes.", output)

    def test_reset_clears_dialogue_references(self):
        output, _ = self.run_script([
            "The cat sat on the mat.",
            ":reset",
            "Where did it sit?",
            ":quit",
        ])

        self.assertNotIn("Yes.", output)
        self.assertIn("I don't understand.", output)

    def test_reset_clears_reasoning_state(self):
        output, _ = self.run_script(["+ owns(Mira, bike)", ":reset", ":status", ":quit"])

        self.assertIn("Facts and rules cleared.", output)
        self.assertIn("Facts: 10", output)
        self.assertIn("Rules: 0", output)

    def test_dividers_surround_each_user_message_not_each_response(self):
        output, _ = self.run_script([
            "+ owns(Mira, bicycle)",
            "? owns(Mira, ?thing)",
            ":quit",
        ])

        self.assertEqual(6, output.count("────────────────────────"))
        self.assertLess(
            output.index("────────────────────────"),
            output.index("Fact added."),
        )
        self.assertLess(
            output.index("Fact added."),
            output.index("────────────────────────", output.index("Fact added.")),
        )

    def test_color_is_disabled_by_default(self):
        output, prompts = self.run_script(["+ owns(Mira, bicycle)", ":quit"])

        self.assertTrue(all("\033[" not in line for line in output))
        self.assertTrue(all("\033[" not in prompt for prompt in prompts))

    def test_color_styles_prompt_and_model_output_when_enabled(self):
        output, prompts = self.run_script(
            ["+ owns(Mira, bicycle)", ":quit"],
            color=True,
        )

        self.assertTrue(all(prompt == "\033[1;36m> \033[0m" for prompt in prompts))
        self.assertTrue(any("\033[1;32mFact added.\033[0m" in line for line in output))
        self.assertTrue(any("\033[1;36m" in line for line in output))
        self.assertTrue(any("\033[2m────────────────────────\033[0m" in line for line in output))

    def test_help_has_visual_section_spacing(self):
        output, _ = self.run_script([":help", ":quit"])

        self.assertIn("", output)
        help_title = output.index("REPL commands")
        self.assertEqual("", output[help_title + 1])


    def test_grounded_yes_no_question_gets_a_fact_supported_answer(self):
        output, _ = self.run_script(["Did the cat sit on the mat?", ":quit"])

        self.assertIn("Yes.", output)

    def test_unknown_yes_no_question_does_not_receive_a_guessed_answer(self):
        output, _ = self.run_script(["Did the cat sit on the rug?", ":quit"])

        self.assertIn("I don't know.", output)
        self.assertNotIn("Yes.", output)


    def test_where_question_gets_a_fact_grounded_natural_language_answer(self):
        output, _ = self.run_script(["Where did the cat sit?", ":quit"])

        self.assertIn("The cat sat on the mat.", output)

    def test_ambiguous_wh_question_does_not_choose_a_world_fact(self):
        output, _ = self.run_script(["Where did the dog sit?", ":quit"])

        self.assertIn("There is more than one possible answer.", output)
        self.assertNotIn("The dog sat on the rug.", output)


if __name__ == "__main__":
    unittest.main()
