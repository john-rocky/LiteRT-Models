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

internal data class Models(val speech: File, val aligner: File) {
    companion object {
        private val speechFile = ModelFile(
            "Model", BuildConfig.MODEL_NAME, BuildConfig.MODEL_SIZE, BuildConfig.MODEL_SHA256,
            BuildConfig.MODEL_URL_BASE + BuildConfig.MODEL_NAME, repairImmediately = true
        )
        private val alignerFile = ModelFile(
            "Aligner", BuildConfig.ALIGNER_NAME, BuildConfig.ALIGNER_SIZE, BuildConfig.ALIGNER_SHA256,
            BuildConfig.ALIGNER_URL
        )

        // The activity enables both input controls only after both files pass.
        fun obtain(dir: File, progress: (String) -> Unit) = Models(
            speechFile.obtain(dir, progress),
            alignerFile.obtain(dir, progress)
        )
    }
}

internal object NativeEngine {
    init { System.loadLibrary("talk_rehearsal") }
    external fun load(model: String, cache: String)
    external fun transcribe(pcm16k: FloatArray): String
}
