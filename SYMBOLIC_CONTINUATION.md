# Proof-directed symbolic continuation

## Purpose

This document defines how the system chooses its next output symbol without a statistical language model.

There is no model training, frequency table, token probability, ranking, or best-guess fallback. The continuation kernel operates on symbolic expressions, applies general rewrite rules by unification, and can require logical premises to be proved from the knowledge base.

## The central distinction

A token prefix is not, by itself, a logical instruction for what comes next.

For example:

~~~text
The old house stood at the edge of
~~~

Many continuations are possible. Nothing in that prefix proves that the next word must be `the`, `a`, `the forest`, or anything else. A symbolic system must not silently turn this underdetermination into a prediction.

A continuation therefore has three inputs:

- **The existing sequence:** the one flat stream of ordinary text and structural turn markers.
- **A symbolic goal:** what the system is currently trying to express or complete, derived from the understood request and current context.
- **Symbolic knowledge and constructions:** facts, inference rules, and reusable realization rules that constrain valid expressions.

The sequence is shared by monologue and dialogue. Their goals differ; their continuation mechanism does not.

## Derivation contract

A rewrite rule has a symbolic pattern, an output expression, and optional logical premises:

~~~text
Pattern + Premises  =>  Replacement
~~~

Variables are bound by unification with the goal. Premises are queried against the ordinary symbolic inference engine. Every replacement variable must be bound by the pattern or proved premise.

The continuation kernel repeatedly expands the leftmost symbolic expression until it reaches a terminal symbol. It returns all successful next-symbol derivations:

- If every successful derivation has the same next symbol, that symbol is justified and may be emitted.
- If successful derivations disagree, the result is **ambiguous**. No branch is silently preferred.
- If no derivation exists, the result is **blocked**.
- If the search bound is reached, the result is **limited**; the kernel does not claim that a candidate is unique.
- When every successful derivation is complete, the continuation is complete.

The emitted symbol is appended to the stream exactly once by the generation kernel. The same process is then repeated for the next symbol. Speaker markers and turn endings are ordinary terminals in this process.

## Shared-stream next-token interface

```python
stream = TokenStream()
stream.append_turn("user", "Please state who owns the bicycle.")

continuation = SymbolicContinuation(
    Expression("WhoOwns", ("bicycle",)),
    rules,
    knowledge=knowledge,
    stream=stream,
)

while True:
    prediction = continuation.predict_next_token()
    # Inspection is non-mutating: the stream is unchanged here.
    decision = continuation.advance()
    if decision.status == "complete":
        break
    if decision.status != "ready":
        break
    # advance() has appended exactly this one token to stream.
```

The continuation owns the append operation when a shared stream is supplied (or creates a private stream when omitted). `predict_next_token()` inspects the same proof search without committing anything. `advance()` commits one token only when all successful derivations agree; ambiguity, blocking, and search limits do not change the stream.

This connects the generic symbolic expansion kernel to the conversation's single token sequence. It does **not** make the kernel infer a goal from raw English: a separate interpreter must still derive the symbolic goal and select relevant knowledge. The kernel itself remains independent of English and tools.

## Concrete symbolic trace

The tests supply a small example knowledge base:

~~~text
owns(Mira, bicycle)
owns(Leo, telescope)
~~~

They also supply a generic relation-statement construction and these symbolic realization rules:

~~~text
WhoOwns(object)  +  owns(person, object)
    => Statement(person, owns, object)

Statement(subject, relation, object)
    => <assistant> Entity(subject) Relation(relation) Entity(object) </turn>

Entity(value)   => value
Relation(value) => value
~~~

The goal is:

~~~text
WhoOwns(bicycle)
~~~

Unification binds `object = bicycle`. The logical premise proves `person = Mira`. The statement construction then expands compositionally:

~~~text
<assistant>
Entity(Mira)
Relation(owns)
Entity(bicycle)
</turn>
~~~

The same rules accept new entity values without adding a rule for each sentence:

~~~text
WhoOwns(telescope)
~~~

The premise binds `person = Leo`, so the resulting sequence is:

~~~text
<assistant> Leo owns telescope </turn>
~~~

This is a proof of the **continuation kernel**, not a claim that the system already understands the English question. The test supplies the symbolic goal and the example construction explicitly. Acquiring those structures from ordinary interaction, and deriving goals from ordinary English, remain unsolved.

## Ambiguity is preserved

If the knowledge base contains both `owns(Mira, bicycle)` and `owns(Leo, bicycle)`, both answers are logically supported.

The system can emit their shared prefix, `<assistant>`, but when the next symbol would be either `Mira` or `Leo`, it reports ambiguity. It must not choose one by frequency, alphabetical order, rule order, or arbitrary search order.

If neither ownership fact exists, the continuation is blocked. The system does not invent an owner.

## What this kernel does not do

It does not:

- parse ordinary English into a symbolic goal;
- infer a question construction from raw words;
- acquire language constructions from examples or interaction;
- decide what a person intends to say in an unconstrained monologue;
- provide a general English grammar, morphology, or article system;
- guarantee that a supplied rewrite rule is true or useful.

The construction rules in the tests are fixture knowledge, not built-in English grammar. This separation is intentional: the kernel is general machinery, while the actual language knowledge and its acquisition mechanism must be developed independently.

## Immediate next milestone

The next milestone is **not another generator or another hand-written list of English productions**. It is a general acquisition and interpretation mechanism that can turn ordinary utterances plus interaction or grounded context into reusable symbolic constructions and goals. Those acquired structures must then drive this same proof-directed continuation kernel.

Acceptance must include held-out combinations, new entity names, changed surface arrangements, logical questions, ordinary-language realization, correction, and negative cases where the system correctly refuses to invent a continuation.
