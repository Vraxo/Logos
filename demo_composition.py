"""Acquire two constructions and compose them in one held-out utterance."""

from symbolic_sequence import EntityState, Scene, UnpointedMultiSession


def pair_scene(first_id, second_id, changed=None, property_name="position"):
    def entity(entity_id, index):
        position = "1" if entity_id == changed and property_name == "position" else "0"
        color = "green" if entity_id == changed and property_name == "color" else (
            "red" if index == 0 else "blue"
        )
        return EntityState.create(entity_id, position=position, color=color)

    return Scene.create(entity(first_id, 0), entity(second_id, 1))


def learn(session, word, property_name, changed_participant):
    first_changed = "mira" if changed_participant == 0 else "box"
    second_changed = "theo" if changed_participant == 0 else "crate"
    session.teach(
        f"Mira {word} the box",
        pair_scene("mira", "box"),
        pair_scene("mira", "box", first_changed, property_name),
    )
    question = session.teach(
        f"Theo {word} the crate",
        pair_scene("theo", "crate"),
        pair_scene("theo", "crate", second_changed, property_name),
    )
    print("Learner:", question.text)

    answers = (True, True, True) if changed_participant == 0 else (
        False, True, True, True
    )
    for answer in answers:
        print("Teacher:", "yes" if answer else "no")
        question, construction = session.answer(answer)
        if question is not None:
            print("Learner:", question.text)
        if construction is not None:
            print("Learned:", construction)


def composition_scene(after=False):
    return Scene.create(
        EntityState.create(
            "mira",
            position="1" if after else "0",
            color="red",
        ),
        EntityState.create("box", position="0", color="blue"),
        EntityState.create(
            "lamp",
            position="0",
            color="green" if after else "yellow",
        ),
    )


def main():
    session = UnpointedMultiSession()

    print("Learning: daxes describes a position change to the first participant")
    learn(session, "daxes", "position", 0)

    print()
    print("Learning: wugs describes a color change to the second participant")
    learn(session, "wugs", "color", 1)

    print()
    utterance = "Mira daxes the box while Mira wugs the lamp"
    print("Teacher:", utterance)
    result = session.interpret_composition(
        utterance,
        composition_scene(),
        composition_scene(after=True),
    )
    print("Learner:", result)
    print("One stream length:", len(session.stream))


if __name__ == "__main__":
    main()
