"""Resolve and correct references across ordinary conversation turns."""

from symbolic_sequence import ConversationResolution, ConversationSession, DialogueQuestion


def show(result):
    if isinstance(result, DialogueQuestion):
        print("Learner:", result.text)
    else:
        print("Resolved:", result.resolved_utterance)


def answer(session, response):
    print("Teacher:", response)
    result = session.answer(response)
    show(result)
    return result


def main():
    session = ConversationSession()

    print("Teacher: Mira and Leo arrived with a bicycle.")
    show(session.receive("Mira and Leo arrived with a bicycle."))

    print()
    print("Teacher: She parked it outside.")
    show(session.receive("She parked it outside."))
    answer(session, "yes")
    answer(session, "She")
    answer(session, "Mira")
    answer(session, "yes")
    answer(session, "yes")
    answer(session, "it")
    answer(session, "a bicycle")
    answer(session, "yes")
    resolution = answer(session, "no")
    assert isinstance(resolution, ConversationResolution)

    print()
    print("Teacher: She moved it beside the gate.")
    show(session.receive("She moved it beside the gate."))
    answer(session, "yes")

    print()
    print("Teacher: She waved.")
    show(session.receive("She waved."))
    answer(session, "no")
    answer(session, "She")
    answer(session, "Leo")
    answer(session, "yes")

    print()
    print("Teacher: She left.")
    show(session.receive("She left."))
    answer(session, "yes")

    print()
    print("Learned references:", session.references)
    print("Conversation turns:", len(session.history))
    print("One stream length:", len(session.stream))


if __name__ == "__main__":
    main()
