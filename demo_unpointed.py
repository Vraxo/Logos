"""Demonstrate active participant and word discovery without token pointing."""

from symbolic_sequence import EntityState, Scene, UnpointedSequenceDialogue


def scene(first_id: str, second_id: str, moved: str | None = None) -> Scene:
    return Scene.create(
        EntityState.create(first_id, position="1" if first_id == moved else "0"),
        EntityState.create(second_id, position="1" if second_id == moved else "0"),
    )


def main() -> None:
    dialogue = UnpointedSequenceDialogue()

    print("Teacher: Mira daxes the box")
    dialogue.teach(
        "Mira daxes the box",
        scene("mira", "box"),
        scene("mira", "box", "box"),
    )

    print("Teacher: Theo daxes the crate")
    question = dialogue.teach(
        "Theo daxes the crate",
        scene("theo", "crate"),
        scene("theo", "crate", "crate"),
    )
    print("Learner:", question.text)

    print("Teacher: no")
    question, _ = dialogue.answer(False)
    print("Learner:", question.text)

    print("Teacher: yes")
    question, _ = dialogue.answer(True)
    print("Learner:", question.text)

    print("Teacher: yes")
    question, _ = dialogue.answer(True)
    print("Learner:", question.text)

    print("Teacher: yes")
    _, construction = dialogue.answer(True)
    print("Learned:", construction)

    print("Teacher: Lina daxes the chest")
    interpretation = dialogue.interpret(
        "Lina daxes the chest",
        scene("lina", "chest"),
        scene("lina", "chest", "chest"),
    )
    print("Held-out interpretation:", interpretation)
    print("Unified stream length:", len(dialogue.stream))


if __name__ == "__main__":
    main()
