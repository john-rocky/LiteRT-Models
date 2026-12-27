# How Who Said What works

When you tap **Who said what?**, the app first finds who speaks when, then writes the words. Both models run with the LiteRT `CompiledModel` API on the CPU.

- **Who speaks:** Nemotron-3-Diarization takes the sound in chunks of 27.2 seconds, with a memory of the voices heard so far, so a person keeps the same number to the end. This part comes from our sample [nemotron3diar](../nemotron3diar).
- **The words:** Nemotron 3.5 ASR Streaming 0.6B takes 320 ms of new sound at a time and is set to English. This part comes from the speech recognition sample of [litert-samples](https://github.com/google-ai-edge/litert-samples) (Apache-2.0).
- **A person for each word:** the two models do not agree to the tenth of a second, so a word next to a change of speaker easily falls to the wrong person. The app therefore settles all words together. A word costs more the less its person is heard while it is said. A change of person costs too, less after a sentence and least after a pause. The cheapest way through the recording wins ([WhoSaid.kt](app/src/main/java/io/github/johnrocky/whosaidwhat/WhoSaid.kt)).

## How often the person is right

We chose the settings of this rule on three meetings of the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml) (CC BY 4.0) and then counted four others (ES2004a, IS1009a, TS3003a and EN2002a, 14,634 spoken words), once from a microphone on the table and once from a mix of headsets. A word counts as matched if the corpus's own transcript has the same word within 2 seconds.

| | Four others, microphone on the table | Four others, headset mix | Three used for choosing, headset mix |
|---|---|---|---|
| Spoken words that were matched | 60.1% | 69.0% | 76.1% |
| Matched words with the right person | 98.0% | 97.9% | 98.85% |
| With a simpler rule (who speaks most during the word) | 96.3% | 96.3% | 97.64% |

The model left out the other words or wrote them differently, much of it where people talk over each other.

The microphone on the table loses words, not people: the number of people was right in all four meetings. The count ran on a computer, with 32-bit files of the speech model; the app has smaller 16-bit and 8-bit ones.

## On the phone

On a Snapdragon Galaxy S26, with the 31-second example playing, it took 2.0 s from the tap on **Who said what?** to a row for each person, and 5.5 s to the last word. The app used up to 2.8 GB of memory. One of the AMI meetings, 15 min 44 s long, took 2 min 40 s in version 0.1, from opening the file to the last word.

The example is an invented meeting. Its four voices were made with [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0). We chose the voices and the pauses between them so that the app gets every word right: the example is not an accuracy test.
