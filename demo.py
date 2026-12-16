"""Run the minimal symbolic sequence continuation demonstration."""

from symbolic_sequence import SequenceEngine, render


def main() -> None:
    engine = SequenceEngine()

    engine.append_user("+ box color red")
    engine.append_user("? box color")
    print("Assistant:", engine.generate_response())

    engine.append_user("+ box color blue")
    engine.append_user("? box color")
    print("Assistant:", engine.generate_response())

    print()
    print("Unified stream:")
    print(render(engine.stream))


if __name__ == "__main__":
    main()
