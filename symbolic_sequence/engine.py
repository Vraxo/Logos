"""Compatibility syntax adapter over the unified symbolic conversation model."""

from __future__ import annotations

from .conversation_model import SymbolicConversationModel
from .inference import Atom, InferenceEngine, parse_atom
from .state import UnsupportedInputError
from .symbolic_continuation import Expression, SequenceRewriteRule, Terminal, Variable
from .tokens import Token, tokenize


class SequenceEngine:
    """Preserve the small + / - / ? notation without owning another engine.

    Facts and rules are stored by the conversation model's InferenceEngine.
    User and assistant tokens share its TokenStream. Query answers are emitted
    by its SymbolicContinuation, exactly like every other assistant sequence.
    """

    def __init__(self, model: SymbolicConversationModel | None = None) -> None:
        self.model = model if model is not None else SymbolicConversationModel()

    @property
    def stream(self):
        return self.model.stream

    @property
    def state(self) -> InferenceEngine:
        """Compatibility access to the shared inference store."""
        return self.model.knowledge

    @property
    def has_continuation(self) -> bool:
        return self.model.has_continuation

    def append_user(self, text: str) -> None:
        """Interpret one legacy symbolic turn using the shared inference state."""
        if self.has_continuation:
            raise RuntimeError("Finish the current assistant continuation first.")

        values = tuple(token.value for token in tokenize(text))
        if not values:
            raise UnsupportedInputError("An input turn cannot be empty.")
        if any(value.startswith("<") and value.endswith(">") for value in values):
            raise UnsupportedInputError("User text cannot contain protocol markers.")

        operator = values[0]
        if operator == "+":
            if len(values) < 4:
                raise UnsupportedInputError(
                    "A fact must look like: + subject relation value..."
                )
            subject, relation = values[1], values[2]
            self._validate_query(relation, subject)
            if any(value.startswith("?") for value in values[3:]):
                raise UnsupportedInputError("Fact values cannot be logic variables.")
            value = " ".join(values[3:])
            self._replace_value(subject, relation, value)
            self.model.append_user_turn(text)
            return

        if operator == "-":
            if len(values) != 3:
                raise UnsupportedInputError(
                    "A retraction must look like: - subject relation"
                )
            subject, relation = values[1], values[2]
            self._validate_query(relation, subject)
            self._remove_values(subject, relation)
            self.model.append_user_turn(text)
            return

        if operator == "?":
            if len(values) != 3:
                raise UnsupportedInputError(
                    "A query must look like: ? subject relation"
                )
            subject, relation = values[1], values[2]
            self._validate_query(relation, subject)
            self.model.append_user_turn(text)
            self.model.begin_continuation(
                Expression("SequenceAnswer", (subject, relation)),
                self._answer_rules(),
            )
            return

        raise UnsupportedInputError(
            "Use '+', '-', or '?' followed by symbolic terms."
        )

    def predict_next_token(self) -> Token | None:
        """Return the shared kernel's next justified token without committing it."""
        decision = self.model.predict_next_token()
        return decision.token if decision.status == "ready" else None

    def continue_one(self) -> Token | None:
        """Commit exactly one token through the conversation model."""
        decision = self.model.advance()
        return decision.token if decision.status == "ready" else None

    def generate_response(self) -> str | None:
        """Complete the current symbolic derivation using the shared token loop."""
        if not self.has_continuation:
            return None
        result = self.model.generate_response()
        return result.text if result.text else None

    def reset(self) -> None:
        """Reset the shared conversation and inference state."""
        self.model.reset()

    def _replace_value(self, subject: str, relation: str, value: str) -> None:
        self._remove_values(subject, relation)
        self.model.knowledge.add_fact_atom(Atom(relation, (subject, value)))
        tokens = tuple(token.value for token in tokenize(value))
        for index, token in enumerate(tokens):
            next_index = f"index_{index + 1}" if index + 1 < len(tokens) else "index_end"
            self.model.knowledge.add_fact_atom(
                Atom("__sequence_token", (subject, relation, f"index_{index}", token, next_index))
            )

    def _remove_values(self, subject: str, relation: str) -> None:
        existing = self.model.knowledge.query_atom(
            Atom(relation, (subject, "?existing"))
        )
        for answer in existing:
            self.model.knowledge.retract_fact_atom(
                Atom(relation, (subject, answer["?existing"]))
            )

        sequence_tokens = self.model.knowledge.query_atom(
            Atom("__sequence_token", (subject, relation, "?index", "?token", "?next"))
        )
        for answer in sequence_tokens:
            self.model.knowledge.retract_fact_atom(
                Atom(
                    "__sequence_token",
                    (
                        subject,
                        relation,
                        answer["?index"],
                        answer["?token"],
                        answer["?next"],
                    ),
                )
            )

    @staticmethod
    def _validate_query(relation: str, subject: str) -> None:
        try:
            parse_atom(f"{relation}({subject}, ?value)")
        except ValueError as error:
            raise UnsupportedInputError(str(error)) from error

    @staticmethod
    def _answer_rules() -> tuple[SequenceRewriteRule, ...]:
        subject = Variable("subject")
        relation = Variable("relation")
        index = Variable("index")
        token = Variable("token")
        next_index = Variable("next_index")
        next_token = Variable("next_token")
        after_index = Variable("after_index")

        return (
            SequenceRewriteRule(
                "answer-start",
                Expression("SequenceAnswer", (subject, relation)),
                (
                    Terminal("<assistant>"),
                    Expression("AnswerToken", (subject, relation, "index_0")),
                ),
                premises=(
                    Atom("__sequence_token", ("?subject", "?relation", "index_0", "?first_token", "?next_index")),
                ),
            ),
            SequenceRewriteRule(
                "answer-token-with-successor",
                Expression("AnswerToken", (subject, relation, index)),
                (
                    Terminal(token),
                    Expression("AnswerToken", (subject, relation, next_index)),
                ),
                premises=(
                    Atom("__sequence_token", ("?subject", "?relation", "?index", "?token", "?next_index")),
                    Atom("__sequence_token", ("?subject", "?relation", "?next_index", "?next_token", "?after_index")),
                ),
            ),
            SequenceRewriteRule(
                "answer-last-token",
                Expression("AnswerToken", (subject, relation, index)),
                (
                    Terminal(token),
                    Terminal("</turn>"),
                ),
                premises=(
                    Atom("__sequence_token", ("?subject", "?relation", "?index", "?token", "index_end")),
                ),
            ),
        )
