"""Learn competing symbolic constructions and clarify ambiguity."""

from symbolic_sequence import EntityState, Scene, UnpointedMultiSession


def scene(first_id: str, second_id: str, moved: str | None = None) -> Scene:
    return Scene.create(
        EntityState.create(first_id, position="1" if first_id == moved else "0"),
        EntityState.create(second_id, position="1" if second_id == moved else "0"),
    )


def teach(
    session: UnpointedMultiSession,
    first_moved: str,
    second_moved: str,
    answers: tuple[bool, ...],
) -> None:
    session.teach(
        "Mira daxes the box",
        scene("mira", "box"),
        scene("mira", "box", first_moved),
    )
    question = session.teach(
        "Theo daxes the crate",
        scene("theo", "crate"),
        scene("theo", "crate", second_moved),
    )
    print("Learner:", question.text)
    for answer in answers:
        print("Teacher:", "yes" if answer else "no")
        question, construction = session.answer(answer)
        if question is not None:
            print("Learner:", question.text)
        if construction is not None:
            print("Stored:", construction)


def main() -> None:
    session = UnpointedMultiSession()

    print("Learning construction one: first participant changes")
    teach(session, "mira", "theo", (True, True, True))
    print("Learned constructions:", len(session.constructions))

    print()
    print("Learning construction two: second participant changes")
    teach(session, "box", "crate", (False, True, True, True))
    print("Learned constructions:", len(session.constructions))

    print()
    print("Teacher: Lina daxes the chest")
    question = session.interpret(
        "Lina daxes the chest",
        scene("lina", "chest"),
        scene("lina", "chest", "chest"),
    )
    print("Learner:", question.text)

    print("Teacher: no")
    question, interpretation = session.answer(False)
    print("Learner:", question.text)

    print("Teacher: yes")
    question, interpretation = session.answer(True)
    print("Resolved:", interpretation)
    print("One stream length:", len(session.stream))


if __name__ == "__main__":
    main()
