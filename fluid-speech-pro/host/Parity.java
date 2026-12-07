package com.fluidspeech.demo;

import java.io.*;
import java.nio.file.*;
import java.util.*;
import kotlin.Unit;
import org.json.*;

/** Runs the Android Kotlin and JNI classes in a desktop JVM with the same PCM input. */
public final class Parity {
    public static void main(String[] args) throws Exception {
        File models = new File(args[0]);
        Path media = Path.of(args[2]);
        Path out = Files.createDirectories(Path.of(args[3]));
        for (String row : Files.readAllLines(media.resolve("index.tsv"))) {
            String[] fields = row.split("\\t");
            Transcript transcript = new Transcript(new File(models, "tokenizer.json"));
            try (InputStream source = Files.newInputStream(media.resolve(fields[2]));
                 Samples pcm = Objects.requireNonNull(PcmWav.Companion.open(source))) {
                Transcription job = new Transcription(pcm, transcript, ignored -> Unit.INSTANCE);
                job.run(models, args[1], "cpu");
                JSONObject record = job.record();
                if (record.getJSONArray("windows").length() > 2) {
                    JSONArray searches = new JSONArray();
                    for (String query : List.of("the", "Holmes", "HOLMES", "Watson", "zzzabsentzzz", "")) {
                        JSONArray hits = new JSONArray();
                        for (Word word : transcript.hits(query)) {
                            hits.put(new JSONArray().put(word.getStart()).put(word.getEnd()).put(word.getSample()));
                        }
                        searches.put(new JSONObject().put("query", query).put("hits", hits));
                    }
                    Files.writeString(out.resolve("search.json"), searches.toString());
                }
                Files.writeString(out.resolve(fields[1] + ".json"), record.toString());
                Files.writeString(out.resolve(fields[1] + ".txt"), transcript.getText());
            }
        }
    }
}
