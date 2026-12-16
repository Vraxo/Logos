"""Demonstrate active word discovery inside one token sequence."""

from symbolic_sequence import SequenceDialogue
from symbolic_sequence.world import EntityState, Scene


def scene(first_id: str, second_id: str, second_position: str = "0") -> Scene:
    return Scene.create(
        EntityState.create(first_id, position="0"),
        EntityState.create(second_id, position=second_position),
    )


def main() -> None:
    dialogue = SequenceDialogue()

    first_before = scene("mira", "box")
    first_after = scene("mira", "box", "1")
    print("Teacher: Mira daxes the box")
    dialogue.teach(
        "Mira daxes the box",
        first_before,
        first_after,
        {0: "mira", 3: "box"},
    )

    second_before = scene("theo", "crate")
    second_after = scene("theo", "crate", "1")
    print("Teacher: Theo daxes the crate")
    question = dialogue.teach(
        "Theo daxes the crate",
        second_before,
        second_after,
        {0: "theo", 3: "crate"},
    )
    print("Learner:", question.text)

    print("Teacher: yes")
    _, construction = dialogue.answer(True)
    print("Learned:", construction)

    held_out_before = scene("lina", "chest")
    held_out_after = scene("lina", "chest", "1")
    result = dialogue.interpret(
        "Lina daxes the chest",
        held_out_before,
        held_out_after,
        {0: "lina", 3: "chest"},
    )
    print("Held-out interpretation:", result)
    print("Unified stream length:", len(dialogue.stream))


if __name__ == "__main__":
    main()
