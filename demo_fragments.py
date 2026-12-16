"""Learn a lexical fragment across changed order and context, then transfer it."""

from symbolic_sequence import EntityState, Scene, UnpointedFragmentSession


def scene(first_id, second_id, changed=None):
    return Scene.create(
        EntityState.create(
            first_id,
            position="1" if first_id == changed else "0",
        ),
        EntityState.create(
            second_id,
            position="1" if second_id == changed else "0",
        ),
    )


def main():
    session = UnpointedFragmentSession()

    print('Teacher: Mira daxes the box')
    session.teach(
        "Mira daxes the box",
        scene("first-mira", "first-box"),
        scene("first-mira", "first-box", "first-mira"),
    )

    utterance = "Before dawn, the crate daxes Theo twice"
    print("Teacher:", utterance)
    question = session.teach(
        utterance,
        scene("second-crate", "second-theo"),
        scene("second-crate", "second-theo", "second-theo"),
    )
    print("Learner:", question.text)

    answers = (
        (True, "Mira"),
        (False, "box"),
        (False, "Before"),
        (False, "dawn"),
        (False, "crate"),
        (True, "Theo"),
        (False, "twice"),
        (True, "daxes"),
        (False, "the"),
    )
    for answer, word in answers:
        print("Teacher:", "yes" if answer else "no", f"({word})")
        question, fragment = session.answer(answer)
        if question is not None:
            print("Learner:", question.text)
        if fragment is not None:
            print("Learned:", fragment)

    print()
    utterance = "At sunrise, lamp daxes Lina beside the cabin"
    print("Teacher:", utterance)
    question = session.interpret(
        utterance,
        scene("held-lamp", "held-lina"),
        scene("held-lamp", "held-lina", "held-lina"),
    )
    print("Learner:", question.text)

    answers = (
        (False, "At"),
        (False, "sunrise"),
        (False, "lamp"),
        (True, "Lina"),
        (False, "beside"),
        (False, "the"),
        (False, "cabin"),
    )
    for answer, word in answers:
        print("Teacher:", "yes" if answer else "no", f"({word})")
        question, interpretation = session.answer(answer)
        if question is not None:
            print("Learner:", question.text)
        if interpretation is not None:
            print("Resolved:", interpretation)

    print("One stream length:", len(session.stream))


if __name__ == "__main__":
    main()
