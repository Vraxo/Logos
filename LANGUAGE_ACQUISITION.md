# Static symbolic language architecture

> This document supersedes the earlier interactive language-acquisition proposal. The filename is retained so existing links continue to work.

## Architectural decision

The system does **not** train, learn, or acquire its generalized language or world knowledge from examples, conversation, or a corpus.

Its language knowledge and world model are authored before runtime as symbolic code and declarative data. Runtime input is interpreted using that existing knowledge. Reasoning may derive temporary conclusions, but it does not modify the language model or permanently add facts from dialogue.

## What is defined up front

The static knowledge layer contains:

- **Lexicon:** words, lexical categories, lemmas, inflections, and semantic identities.
- **Grammar:** reusable compositional constructions and constraints over their parts.
- **Semantic frames:** how grammatical structures compose into predicates and roles.
- **World model:** entities, properties, relations, events, and explicit facts.
- **Realization knowledge:** how symbolic meanings are expressed as ordinary language.

These are generalized structures and facts, not a catalog of example sentences or prewritten answers. A new combination should work because the same grammar and semantic rules apply to its parts.

## What is programmed

The runtime consists of general mechanisms:

1. Tokenize and maintain one ordered stream, including ordinary words and structural turn markers.
2. Parse prefixes and complete utterances using the declared grammar.
3. Compose lexical meanings and grammatical structures into symbolic expressions.
4. Resolve variables and constraints against the declared world model.
5. Apply general inference and preserve multiple supported interpretations.
6. Realize a justified expression as a sequence of ordinary-language tokens.
7. Emit the next token only when the available derivations support it; otherwise expose ambiguity, insufficient knowledge, or a search limit.

The runtime must not use token frequencies, learned weights, probabilities, training examples, or arbitrary rule-order preferences to choose an output.

## Runtime boundaries

- Conversation can provide temporary context for reasoning, but it does not train or mutate the model.
- Explicit facts in the initial world-data files are model knowledge.
- A user correction can clarify the current interpretation, but it must not silently rewrite the static lexicon or grammar.
- Missing or ambiguous knowledge must not be replaced with a confident guess.
- No task-specific handler or prewritten response is a substitute for compositional rules.

## Current static continuation prototype

`SymbolicLanguageContinuation` is the first non-learning end-to-end slice. Its declarative data is in `symbolic_sequence/english_core.json`:

- Grammar: sentence, noun phrase, verb phrase, prepositional phrase.
- Verb constructions: prepositional complements and direct objects.
- Lexical entries: determiners, nouns, verbs, and prepositions.
- Semantic frames: mappings from verb/complement structures to predicates.
- World facts: explicit relations such as `sits_on(cat, mat)` and `chases(cat, mouse)`.

The same grammar and runtime mechanism can complete:

~~~text
the cat sat on the  -> mat
the dog sat on the  -> rug
the cat chased the  -> mouse
the dog chased the  -> squirrel
~~~

These outputs are supported by the predeclared world facts. The system does not learn from the displayed examples. They are not training data.

This is still a deliberately tiny English fragment. It does not yet support general questions, modifiers, clauses, pronouns, broad morphology, or open-ended conversation. The current implementation also bounds completion search and reports when the bound is insufficient.

## Legacy experiments

Earlier experiments in this directory explored interactive language learning, manual role selection, phrase confirmation, reference correction, and narrow scene grounding. They remain historical prototypes only. They are **not** the intended architecture and must not be extended as the route to general language competence.

The active direction is static symbolic knowledge plus general parsing, semantic composition, reasoning, and generation.

## Next milestones

1. Broaden the declarative grammar and lexicon without introducing per-example handlers.
2. Continue extending the shared `TokenStream` protocol. The current prototype recognizes completed user-turn boundaries and open assistant segments; user-turn meaning is not yet interpreted.
3. Add general question constructions and answer realization over the world model.
4. Support compositional modifiers, multiple clauses, reference, and tense/aspect using static linguistic/world knowledge.
5. Verify held-out combinations, ambiguity, and unsupported cases without any runtime learning.
