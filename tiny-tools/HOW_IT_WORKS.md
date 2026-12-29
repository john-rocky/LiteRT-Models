# How Tiny Tools works

The model writes no program and draws nothing. Eight kinds of tools are already in the app. The model answers two short questions, and the app builds the tool from the answers. For `Leo's chores: dishes $1, dog walk $2, car wash $5`:

1. Which of the eight kinds fits the sentence? The answer is one word: `total`. If the model finds no kind that fits, the answer is `none`, and the app says that it can't make that one.
2. What goes into the blanks of that kind's form? The answer is JSON: `{"title":"Leo's chores","unit":"$","lines":[{"name":"Dishes","amount":1},{"name":"Dog walk","amount":2},{"name":"Car wash","amount":5}]}`.

The app draws the three buttons and does the adding itself. For a calculator, the model also writes the formula, such as `cost / people`, and the app works it out. A change asks only the second question, with the tool's JSON in front of your words.

## What you can take over

The second question, from [Maker.kt](app/src/main/java/io/github/johnrocky/tinytools/Maker.kt), shortened: stopping an answer (`cancelProcess()`), `close()`, `extraContext`, the token limits and the `thinkingConfig` that also goes with the message are left out. The first one works the same way, but its answer is one word. Of its 40 examples, 37 stand in the instructions as one list, and only three are earlier turns. For a new tool, the second question leaves out the examples of changes.

```kotlin
// examples: pairs of a sentence and its JSON, as Message.user(…) and Message.model(…)
val conversation = engine.createConversation(ConversationConfig(
    systemInstruction = Contents.of(form.system),
    initialMessages = examples,
    samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0, seed = 0),
    thinkingConfig = ThinkingConfig(enableThinking = false),
    prefillPrefaceOnInit = true,
    enableResponseFormat = held,
))
conversation.sendMessageStream(Message.user(words), callback,
    responseFormat = if (held) ResponseFormat.json(form.shape) else null)
```

- **Instructions first.** Each question is a new conversation. Once the model is loaded, the app opens the first one as soon as you tap the text field, so the model reads its instructions while you type. `createConversation` returns after about 0.4 s on a Snapdragon Galaxy S26, before the model has read them, so call it early and off the main thread.
- **Free first, then held to the schema.** The first try runs with `held = false`, and [Shape.kt](app/src/main/java/io/github/johnrocky/tinytools/Shape.kt) checks the answer against the JSON schema while it is written. If the answer leaves the schema or ends too early, the app asks again with `held = true`; LiteRT-LM's response format then keeps it inside the schema. For the one-word answer of the first question, that format is `ResponseFormat.regex`.
- **A tool from unfinished JSON.** [Tool.kt](app/src/main/java/io/github/johnrocky/tinytools/Tool.kt) closes the open quotes and brackets, so the screen can show what is there. A number waits until it is complete, because its next digit may be missing. When the model has finished a part, its words move down from your sentence into the next empty place. The words that turn yellow in your sentence are found by the app, not by the model: [Marks.kt](app/src/main/java/io/github/johnrocky/tinytools/Marks.kt) looks for each name that is there. A name that is not in your sentence fills its place at once. How many empty places there are at first is the app's guess from your sentence; the finished tool has as many parts as the model wrote.
- **Head start.** When you pause while typing the sentence for a new tool, the app already asks the first question and lets the model read the instructions of the second. It does not do this in battery saver or once Android calls the phone moderately warm. With the head start, the kind can already be known when you tap Send. The app still shows all eight for at least 0.35 s and then the picked one lit for at least 0.65 s, while the model already writes the tool.

On a Snapdragon Galaxy S26, the total above was ready to use 3.1 to 5.8 s after Send (median 4.6 s) in nine films in which Send was tapped 0.5 to 2.7 s after the last letter.

The instructions, examples and schemas are in [forms.json](app/src/main/assets/forms.json). We wrote them for Qwen3.5-4B.

## How often it is right

On a Snapdragon Galaxy S26, we tried 128 sentences that nobody had used before, written by another AI that saw neither the instructions nor the model: 12 for each kind and 32 that no kind fits.

- 84 of the 96 that fit a kind became the tool that was asked for: the right kind, and every name and number right in the eyes of two AIs that were told only how the kinds work.
- Of the other 12, three were of another kind and nine had a wrong content.
- 25 of the 32 that no kind fits were refused. The other seven got a tool that cannot do it, such as a counter for how many people are in a photo.
