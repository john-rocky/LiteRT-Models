/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.talkrehearsal.demo

import java.io.IOException
import java.io.InputStream
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ModelFileTest {
    @get:Rule val folder = TemporaryFolder()
    private val hash = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" // abc
    private val aligner = ModelFile("Aligner", "aligner-int8.tflite", 3, hash, "https://example.org/a")
    private val speech = ModelFile("Model", "speech.litertlm", 3, hash, "https://example.org/b",
        repairImmediately = true)
    private val file get() = folder.root.resolve("aligner-int8.tflite")
    private val partial get() = folder.root.resolve("aligner-int8.tflite.part")

    @Test fun offlineStaging() {
        file.writeText("abc")
        partial.writeText("old")
        assertEquals(file, aligner.obtain(folder.root, {}) { error("network") })
        assertFalse(partial.exists())
    }

    @Test fun downloadsThenReopensOffline() {
        val lines = mutableListOf<String>()
        aligner.obtain(folder.root, { lines.add(it) }) { "abc".byteInputStream() }
        assertEquals("abc", file.readText())
        assertEquals("Downloading aligner · 100%", lines.last())
        assertFalse(partial.exists())
        assertEquals(file, aligner.obtain(folder.root, {}) { error("network") })
    }

    @Test fun offlineErrorsNameTheMissingFile() {
        for ((model, name) in listOf(speech to "Model", aligner to "Aligner")) {
            val error = assertThrows(ModelProblem::class.java) {
                model.obtain(folder.root, {}) { throw IOException("offline") }
            }
            assertEquals("$name missing. Connect once to download it, then retry.", error.line)
        }
        assertTrue(folder.root.list()!!.isEmpty())
    }

    @Test fun badStagedHashThenRetry() {
        file.writeText("abd")
        val error = assertThrows(ModelProblem::class.java) {
            aligner.obtain(folder.root, {}) { error("network") }
        }
        assertEquals("Aligner verification failed. Connect to download a valid copy.", error.line)
        assertFalse(file.exists())
        aligner.obtain(folder.root, {}) { "abc".byteInputStream() }
        assertEquals("abc", file.readText())
    }

    @Test fun rejectsWrongLengthAndHashWithoutInstalling() {
        for (contents in listOf("ab", "abcd", "abd")) {
            val error = assertThrows(ModelProblem::class.java) {
                aligner.obtain(folder.root, {}) { contents.byteInputStream() }
            }
            assertEquals("Aligner verification failed. Connect to download a valid copy.", error.line)
            assertFalse(partial.exists())
            assertFalse(file.exists())
        }
    }

    @Test fun interruptedStreamCleansUp() {
        assertThrows(ModelProblem::class.java) {
            aligner.obtain(folder.root, {}) {
                object : InputStream() {
                    var first = true
                    override fun read(): Int {
                        if (!first) throw IOException("interrupted")
                        first = false
                        return 97
                    }
                }
            }
        }
        assertFalse(partial.exists())
        assertFalse(file.exists())
    }

    @Test fun repairsSpeechModel() {
        folder.newFile("speech.litertlm").writeText("abd")
        val result = speech.obtain(folder.root, {}) { "abc".byteInputStream() }
        assertEquals("abc", result.readText())
    }
}
