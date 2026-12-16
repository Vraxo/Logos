"""Teach a relation fact, then retrieve it from a differently worded turn."""

from symbolic_sequence import RelationalDialogueSession, RelationQuestion


def show(result):
    if isinstance(result, RelationQuestion):
        print("Learner:", result.text)
    else:
        print("Result:", result)


def answer(session, value):
    print("Teacher:", value)
    result = session.answer(value)
    show(result)
    return result


def teach(session, utterance, subject, relation, object_):
    print("\nTeacher:", utterance)
    show(session.receive_fact(utterance))
    answer(session, subject)
    answer(session, relation)
    answer(session, object_)
    answer(session, True)


def ask(session, utterance, subject, relation):
    print("\nTeacher:", utterance)
    show(session.receive_query(utterance))
    answer(session, subject)
    return answer(session, relation)


def main():
    session = RelationalDialogueSession()

    teach(session, "In the old journal, Mira owns a bicycle.", "Mira", "owns", "a bicycle")
    teach(session, "After moving, Mira also owns a scooter.", "Mira", "owns", "a scooter")

    result = ask(
        session,
        "Can you list what Mira owns, based on the journal?",
        "Mira",
        "owns",
    )
    assert result.status == "ambiguous"
    assert result.objects == ("a bicycle", "a scooter")

    result = ask(
        session,
        "The archive says that Leo owns a telescope. What is recorded?",
        "Leo",
        "owns",
    )
    assert result.status == "unknown"

    print("\nStored facts:", session.facts)
    print("One stream length:", len(session.stream))


if __name__ == "__main__":
    main()
