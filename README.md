# Logos — symbolic sequence architecture

Logos is an independent symbolic research project. It contains a small first-order inference kernel and several deliberately narrow language-acquisition experiments.

**This is not a general conversational English system.** It uses no neural weights, pretrained models, embeddings, corpus lookup, or production Lattice code.

## Run

~~~sh
python -m unittest discover -s tests -v
python chat.py
~~~

## Execution scalability

The current implementation is a CPU reference prototype. The planned execution architecture is GPU-first: symbolic semantics remain backend-independent, while facts, rules, substitutions, active derivations, and proof state move toward compact device-resident representations. This is a roadmap, not a claim that GPU execution already exists.

- [GPU execution architecture and phased migration roadmap](GPU_EXECUTION_ROADMAP.md)
- [Repeatable runtime performance benchmarks and comparison rules](PERFORMANCE.md)

## Proof-directed symbolic continuation

The new `SymbolicContinuation` kernel expands an explicit symbolic goal one terminal at a time. Rewrite rules use unification and may require premises to be proved by the existing `InferenceEngine`. A token is emitted only when all successful derivations agree; ambiguity, missing proof, and search limits are reported rather than guessed.

This is not statistical training or next-token prediction. The kernel does not count token transitions or rank likely words. It is also not an English parser: the symbolic goal and language constructions must already exist. See [the continuation architecture and limitations](SYMBOLIC_CONTINUATION.md).

## Raw sequence continuation

`RawSequenceContinuation` accepts an ordinary text prefix directly and analyzes its tokens without a symbolic goal, rewrite rules, corpus, or training phase.

~~~python
from symbolic_sequence import RawSequenceContinuation

continuation = RawSequenceContinuation()

print(continuation.continue_text("1 2 3"))
# proposed: 4, under the constant-difference hypothesis

print(continuation.continue_text("red blue red blue"))
# proposed: red, under the repeating-block hypothesis

print(continuation.continue_text("the cat sat on the"))
# underdetermined: no continuation is justified by the implemented patterns
~~~

The first implementation recognizes two general inductive structures: constant-step integer sequences and repeated symbolic blocks. These are explicit pattern hypotheses, not logical entailments: every finite prefix admits alternative futures. A result marked `proposed` therefore exposes the pattern and its explanation. A prefix outside these structures returns `underdetermined` rather than an arbitrary word.

This is a small sequence-pattern capability, not ordinary-language continuation. It does not yet know that "the cat sat on the" could be continued with "mat"; that requires acquired linguistic structure and context, which remain separate work.

## Semantic dialogue planning
The planner owns a temporary, role-aware `DialogueContext` separate from static language and world knowledge. It tracks the latest subject and object arguments, allowing `it` to resolve according to whether it appears in the subject or object position. Unresolved pronouns are not guessed, and `:reset` clears this discourse state.
Resolved referents are retained after questions as well as statements. For example, after `Where is the cat?`, a follow-up `Is it black?` resolves `it` to `cat`; `What color is it?` uses the same discourse binding. Answering a question therefore does not accidentally erase or fail to establish the topic of the conversation.

The planner returns semantic response meanings for affirmation and uncertainty. The planner also returns semantic meanings for uncertainty caused by unsupported language and for ambiguous answers. These are realized through declared grammar constructions (`I don't understand.` and `There is more than one possible answer.`), so the REPL does not manufacture those sentences itself.

The REPL realizes those meanings through the same declarative grammar used for ordinary language, so replies such as `Yes.` and `I don't know.` are generated from lexical entries and productions rather than embedded as response strings in the dialogue policy. These are still a small set of declared response constructions, not open-ended conversation.


Ordinary user turns now pass through a separate meaning-directed dialogue planner:

`text → compositional parse → semantic query/grounding → dialogue plan → surface response`
Declarative clauses can be coordinated with `and` and `or`. The grammar composes them into nested logical meanings, and the evaluator applies their truth tables recursively: `and` is false if any conjunct is explicitly false and true only when all are true; `or` is true if any disjunct is true and false only when all are explicitly false. Missing evidence remains unknown. The grammar also encodes their standard precedence: `and` binds more tightly than `or`, so `A and B or C` composes as `(A and B) or C`, while `A or B and C` composes as `A or (B and C)`. This grouping is determined by grammar structure, not a post-parse string rewrite. Conditional clauses now use the same recursive logical representation: `if A, then B` is true when A is explicitly false or B is true, false when A is true and B is explicitly false, and otherwise unknown. Contradictory evidence remains unresolved. The same inverse grammar realizes the compound meaning, and discourse context follows the final clause's subject/object roles. The same inverse grammar realizes the compound meaning, and discourse context follows the final clause's subject/object roles.
Within a compound turn, referents are resolved in clause order: a pronoun in a later conjunct can refer to an entity introduced in an earlier conjunct. Candidate parses use isolated temporary context, and only the selected interpretation updates the conversation's persistent discourse state.


A locative copular question such as `Where is the cat?` uses the same wh-slot binding and a `be`/prepositional-phrase frame, realizing the answer as `The cat is in the house.`

A `What color is the cat?` construction leaves the adjective slot open and resolves it through the same `be`/adjective verb frame, then realizes the bound meaning as `The cat is black.`
Adjective meanings carry an explicit property alongside their value. The same grammar and `be`/adjective frame now handle color and size: `What color is the cat?` yields `The cat is black.`, while `What size is the cat?` yields `The cat is small.` The query's property is matched against the declared verb-frame property, preventing answers from unrelated adjective domains from leaking into one another.

Copular property claims and questions use the same semantic-frame and truth-evaluation path as action clauses. Property domains are declared on adjective meanings and verb frames; adding another property does not require another copula-specific query handler.

The world model may also declare explicit `negative_facts`. A proposition is false only when such a fact matches; absence from both positive and negative facts remains unknown. Contradictory positive and negative evidence is kept unresolved rather than resolved by arbitrary precedence. Grounded generation is also conservative across lexical ambiguity: if one complete parse is supported but another remains unknown, the surface sentence is not reported as grounded. Explicit contradictory evidence may eliminate a reading; missing evidence may not. The planner receives parsed meanings rather than inspecting prompt wording. Declarative claims and yes/no questions share the same proposition-grounding operation; wh-questions bind an unfilled argument through the declared verb frames and world facts. Multiple bindings remain ambiguous, and missing facts remain unknown under the open-world assumption. The REPL is only a surface renderer; it no longer owns the semantic decision tree.

This is an architectural separation, not a claim of broad conversational ability. The current grammar still covers a small English fragment, and the surface response vocabulary is limited.

## Static symbolic language continuation (non-learning)

`SymbolicLanguageContinuation` uses language knowledge and world knowledge that are already present when it starts. There is no example acquisition, training, weight update, or adaptation from dialogue.

Declarative knowledge is separated by purpose:

- `symbolic_sequence/english_core.json` contains the compositional grammar, lexical categories and meanings, feature-agreement constraints, and verb/complement semantic frames.
- `symbolic_sequence/world_core.json` contains explicit facts about entities and their relationships.

The loader combines both files into the same knowledge structure used by the reasoning engine. Language rules therefore remain independent of any particular world model.

The implementation supplies generic parsing, semantic-template evaluation, frame resolution, and fact lookup. It does not contain a special handler for the cat sentence.

~~~python
from symbolic_sequence import SymbolicLanguageContinuation

model = SymbolicLanguageContinuation()

print(model.continue_text("the cat sat on the"))
# proposed: mat

print(model.continue_text("the dog sat on a"))
# proposed: rug

print(model.continue_text("the dog sat on the"))
# ambiguous: ottoman, rug

print(model.continue_text("the bird sat on the"))
# proposed: branch

print(model.continue_text("the cat sat"))
# proposed: on, because a supported complete sentence exists after that preposition

print(model.continue_text("the cat chased the"))
# proposed: mouse, through the direct-object construction

print(model.generate_text("the cat sat on the"))
# complete: generated_symbols=("mat", ".")

print(model.generate_text("the cat sat"))
# complete: generated_symbols=("on", "the", "mat", ".")

print(model.generate_text("the cat"))
# ambiguous, with candidate_completions containing four fully grounded sentences

meaning = {
    "kind": "clause",
    "subject": {"kind": "entity", "value": "cat", "definiteness": "definite"},
    "verb_phrase": {
        "kind": "verb_phrase",
        "lemma": "sit",
        "tense": "past",
        "complement": {
            "kind": "prepositional_phrase",
            "relation": "on",
            "object": {"kind": "entity", "value": "mat", "definiteness": "definite"},
        },
    },
    "ending": {
        "kind": "terminal_punctuation",
        "mark": ".",
        "sentence_type": "declarative",
    },
}
print(model.generate_from_meaning(meaning))
# complete: generated_symbols=("the", "cat", "sat", "on", "the", "mat", ".")

print(model.continue_text("the dog sat on an"))
# proposed: ottoman; "an" requires a vowel-initial noun

print(model.continue_text("the dog sat on a"))
# proposed: rug; "a" requires a consonant-initial noun

from symbolic_sequence import Token, TokenStream

stream = TokenStream()
stream.append_turn("user", "Please finish this prefix.")
stream.append(Token("<assistant>"))
stream.append_text("the cat sat on the")
print(model.continue_sequence(stream).next_symbol)
# mat; same continuation mechanism, with prior turns retained in the flat stream
~~~

For a prefix such as `the cat sat`, the continuation search explores the remaining grammar and emits a token when every supported completion agrees on it. If a prefix such as `the cat` has several valid meanings, the result retains the complete grounded sentence candidates instead of selecting one arbitrarily. The REPL displays those candidates so the reason for a stop is visible.

The same grammar also exposes `realize_meaning(meaning)`, which performs language realization without asserting that the proposition is true. `generate_from_meaning` remains the stricter operation that additionally requires world-fact support. This keeps grammatical well-formedness, semantic realization, and factual grounding as separate operations.

The same grammar now supports meaning-directed generation through `generate_from_meaning(meaning)`. The input is a fully specified symbolic clause, including its subject and object definiteness, verb lemma and tense, complement, and sentence ending. A generic inverse of the declarative semantic templates maps that meaning back to lexical entries, applies the same feature constraints used by parsing, and verifies the resulting sentence against the world model. It does not choose a meaning from an ambiguous text prefix; the intended meaning must come from a dialogue planner or another reasoning process.

Punctuation is part of the token sequence and grammar, not a post-generation formatter rule. The tokenizer separates punctuation from adjacent words while preserving protocol markers as single tokens. The declarative sentence production requires a `SentenceEnding` terminal, currently licensed as a period (`.`). A completed clause therefore proposes `.` as its final token, and the renderer attaches it to the preceding word for display. Other punctuation characters are preserved as distinct tokens, but question and exclamation constructions beyond the declared question forms are not yet in this grammar; declarative coordination with `and` and `or` is supported.

The same engine accepts the shared flat `TokenStream`: a completed user turn is followed by `<assistant>`, and an open assistant segment is continued with the same grammar/world-model operation. The user utterance is retained in the stream but is not yet semantically interpreted, so this is turn-structure integration rather than complete dialogue understanding.

This is an intentionally tiny English fragment, not general English competence. It demonstrates the intended architecture: predeclared symbolic knowledge plus general composition and reasoning. Expanding language coverage means adding accurate declarative linguistic/world knowledge and general mechanisms—not learning from conversational examples.

## Sequential tool generation and workspace execution

A natural-language action request is interpreted into a symbolic effect. The shared continuation kernel then emits a complete tool-call sequence, one token at a time. The executor is environmental infrastructure: it validates and runs only a completed call already present in the conversation stream, then appends a structured result to that same stream.

For the deliberately underspecified request `Create a file.`, the `create_file` capability declares a reusable `resource_name` fallback for its required path. The model derives the resource name from the goal and applies the declared naming pattern, producing `new_file.txt`; it does not ask for a filename or use a handler for that exact sentence. The workspace executor creates the file without overwriting an existing file and rejects absolute paths or paths that escape the configured workspace. The generated response is based on the executor's structured result.

The REPL uses the current directory as its workspace. Tests and benchmark runs use isolated temporary directories. This is a narrow action-generation demonstration, not yet a general coding agent: only the registered workspace operation can execute, and broader planning, inspection, and recovery remain future work.

## Existing components and historical experiments

> The interactive learners, manual relation dialogue, and reference-acquisition experiments below are historical prototypes. They are not part of the target model architecture. The target uses predeclared symbolic language and world knowledge; see [the static symbolic language architecture](LANGUAGE_ACQUISITION.md).


- **Raw sequence continuation:** direct analysis of ordinary token prefixes for repeating blocks and constant-step integer patterns. Returns explicit hypotheses or an underdetermined result.
- **Proof-directed symbolic continuation:** unification-driven expansion with optional logical premises and proof-preserving ambiguity. General kernel only; no built-in English grammar.
- **Symbolic inference:** open-vocabulary predicates, variables, unification, reusable rules, and query evaluation. Its REPL requires explicit symbolic notation; it is not an English interface.
- **Reference memory:** stores speaker-confirmed lexical back-references across turns. It does not infer pronouns or sentence meaning.
- **Grounded phrase acquisition:** compares two ordinary utterances paired with before/after scenes, proposes shared lexical candidates, and asks the speaker to confirm a phrase-to-observed-property association. Scene entity IDs must occur as words in the utterance. It can reuse a confirmed phrase with a new entity name in a held-out utterance.

## Grounded phrase acquisition

The new GroundedPhraseLearner accepts whole utterances and scenes. It does not ask the speaker for token indices or grammatical roles. It compares two examples with the same single-entity property change, finds lexical material shared across the utterances, excludes entity IDs grounded in each scene, and asks whether a candidate phrase expresses the observed change.

A minimal example:

~~~python
from symbolic_sequence import EntityState, GroundedPhraseLearner, Scene

learner = GroundedPhraseLearner()

before = Scene.create(
    EntityState.create("Mira", position="left"),
    EntityState.create("box", color="blue"),
)
after = Scene.create(
    EntityState.create("Mira", position="right"),
    EntityState.create("box", color="blue"),
)
learner.observe("Mira daxes the box", before, after)

# A second example with different entity words, same observed change.
before = Scene.create(
    EntityState.create("Mira", position="left"),
    EntityState.create("lamp", color="red"),
)
after = Scene.create(
    EntityState.create("Mira", position="right"),
    EntityState.create("lamp", color="red"),
)
question = learner.observe("Mira daxes the lamp", before, after)
print(question.text)
learner.answer(True)
~~~

A later utterance such as "Leo daxes the crate" can be checked against a scene in which Leo's position changed. This is a narrow grounded lexical association, not general sentence understanding.

## Explicit limitations

The grounded learner does **not** infer grammar, argument structure, tense, negation, quantification, questions, or arbitrary word meanings. It uses exact entity-name matching and a single changed entity/property signature. Its candidate selection can include function words such as "the"; confirmation is required. Its generated interpretation is a structured result, not a natural-language conversational answer.

The broader goal remains bidirectional natural-language understanding and generation. None of the current experiments meets that goal. More predicates, rules, commands, demos, or stored utterances do not count as progress by themselves.


### Compositional input understanding

A complete sentence can now be interpreted through the same declared grammar and semantic templates used by generation:

~~~python
result = model.understand_text("The cat sat on the mat.")

print(result.status)
# complete

print(result.interpretations[0].meaning)
# A compositional clause meaning with subject, verb phrase, tense,
# prepositional relation, object, definiteness, and sentence ending.
~~~

The interpreter parses the full sentence, composes its meaning from grammar and lexical entries, then checks the resulting predicate and arguments against the world model. It distinguishes malformed/unrecognized input from syntactically valid but unsupported claims. Multiple distinct supported meanings remain explicitly ambiguous.

This is still a narrow declarative-sentence fragment. It does not yet interpret questions, negation, pronouns, arbitrary clauses, or conversational intent. The next layer must use these meanings and the dialogue context to determine what response meaning to express; it must not select a canned response from the input wording.


### First dialogue question

The declarative grammar now also contains a yes/no question construction:

~~~python
result = model.understand_text("Did the cat sit on the mat?")
# complete: a composed yes_no_question meaning grounded by sits_on(cat, mat)
~~~

The REPL treats ordinary text as a completed user turn, not as an assistant generation prefix. It answers "Yes." only when the parsed proposition is supported by an explicit world fact. Prefix continuation remains available through the explicit `:continue <prefix>` command. A question that parses but has no matching fact receives "I don't know." The world model remains unchanged; dialogue does not silently turn user statements into permanent facts.

This is the first narrow dialogue act, not a general dialogue planner. It currently handles past-tense yes/no questions for the declared "sit on" construction. It does not infer a negative answer from absence, because the world model uses open-world reasoning.


### Symbolic wh-question resolution

The same grammar now represents a wh-question as a semantic query with an unbound object argument. The question word declares the expected verb-frame kind; the resolver binds that argument from matching world facts and sends the completed clause meaning through the existing realizer.
 Each verb frame also carries an `answer_template` describing how its bound arguments become a semantic complement. The resolver instantiates that template generically, so adding a new direct-object or prepositional verb frame does not require adding another complement-specific response branch in code.

```python
print(model.answer_question("Where did the cat sit?"))
# complete: ("The cat sat on the mat.",)

print(model.answer_question("Who did the cat chase?"))
# complete: ("The cat chased the mouse.",)

print(model.answer_question("Where did the dog sit?"))
# ambiguous: two grounded answers; no arbitrary choice
```

This is still a small declared question grammar, not general English question understanding. It demonstrates one reusable operation: parse a question into a variable-bearing semantic structure, query the relevant relation frame, bind the unknown argument, and realize the resulting meaning. Multiple bindings remain ambiguous; missing facts do not become guessed answers.


### Parsing before world grounding

Compositional parsing is now an independent operation:

```python
parsed = model.parse_text("The cat sat on the rug.")
# complete: a clause meaning with cat, sit, past, on, rug

grounded = model.understand_text("The cat sat on the rug.")
# unsupported: the grammar understands the proposition,
# but the world model contains no matching fact.
```

This separates three questions that must not be conflated:

1. Can the declared grammar parse the utterance?
2. What compositional meaning does it express?
3. Does the current world model support that meaning?

A sentence can therefore be understood without being accepted as true. Parsing does not add facts or update static knowledge. This distinction is a prerequisite for dialogue: response planning must receive what the user meant even when the system cannot verify the proposition.


## Practical capability benchmark

Development progress is evaluated against actual user-facing prompts and generated responses, not architectural size. The 78-case suite covers continuation, grounded language, questions, logical composition, multi-turn context, physical state changes, and deliberate out-of-scope requests.

Run it from the repository root:

```sh
python benchmark.py
python benchmark.py --review
```

The report compares each response with a human-reviewed baseline. Unchanged approved responses and previously rejected exact outputs are skipped; new or changed outputs require review. See [the benchmark protocol](BENCHMARK.md) for the review rules and development cycle.

### Symbolic physical state and action effects

The dialogue planner can maintain a temporary physical world independently of the static fact base. Its current containment relation gives each item at most one immediate container, supports nested containment, and rejects cycles. A declared verb-frame effect can assert containment, transfer an existing item to a destination, update an entity property, move an entity between locations, remove an item from a known container, place a detached item into a destination, decrement a known item quantity, transfer quantities between containers, or add quantities to containers. Transferring an item preserves its identity and removes it from its previous container; property changes replace the current value and can be reversed by a later action.

The English grammar declares the relevant constructions and their state effects as data. The planner does not inspect the example sentence or special-case the words "glass", "water", "bottle", or "pour". Dialogue-only vocabulary and productions are excluded from prefix-continuation search so expanding the dialogue grammar does not enlarge the continuation search space.

Benchmark dialogues exercise containment transfer, nested containers, multiple contents, partial transfers, and property changes such as turning a lamp on or closing a door. The expected behavior follows from the updated state, not from memorized example answers. Reset clears this temporary world state.



## Repository

This is the standalone home of the symbolic-sequence project, migrated from [`Vraxo/Lattice-Next`](https://github.com/Vraxo/Lattice-Next/tree/main/experiments/symbolic-sequence). The implementation, tests, demos, and benchmark review ledger are retained here. See [MIGRATION.md](MIGRATION.md) for provenance.
