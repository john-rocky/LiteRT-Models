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

import java.io.File
import org.junit.Assert.*
import org.junit.Test

class AudioTest {
    @Test fun playbackUsesOriginalSamples() {
        val file = File.createTempFile("audio", ".wav")
        try {
            val audio = floatArrayOf(-1f, 0f, 0.5f, 32767f / 32768f)
            writeWave(file, audio)
            assertArrayEquals(audio, Pcm.decode(file.inputStream()), 0f)
            assertThrows(Exception::class.java) { Pcm.decode(file.readBytes().copyOf(45).inputStream()) }
        } finally {
            file.delete()
        }
    }

    @Test fun globalWordTimes() {
        assertEquals(Word("a", 25.25, 25.5), Word("a", .25, .5).shifted(25.0))
        assertNull(Word("?", null, null).shifted(25.0).start)
    }
}
