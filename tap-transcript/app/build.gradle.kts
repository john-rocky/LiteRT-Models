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

import java.net.URI

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val modelName = "cohere-transcribe-2.0-nano_int8.litertlm"
val modelSha = "728798b83f9c634cc300f91ba3c105fdf6a3f83e0f0194d4ddfcd7bee1d6d299"
val modelBase = "https://huggingface.co/litert-community/cohere-transcribe-2.0-nano/resolve/f5426b1e94ab3f4db66fda8fcbe473b39b5b6e4a/"

val alignerUrl = providers.gradleProperty("ALIGNER_URL").get().trim()
val alignerSha = providers.gradleProperty("ALIGNER_SHA256").get().trim().lowercase()
require(URI(alignerUrl).run { scheme == "https" && host != null && userInfo == null && fragment == null }) {
    "Set ALIGNER_URL to a public HTTPS file URL."
}
require(Regex("[0-9a-f]{64}").matches(alignerSha)) { "ALIGNER_SHA256 must contain 64 hex digits." }

android {
    namespace = "com.talkrehearsal.demo"
    compileSdk = 36
    ndkVersion = "29.0.14206865"
    defaultConfig {
        applicationId = "com.litertmodels.taptranscript"
        minSdk = 31
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
        ndk { abiFilters += "arm64-v8a" }
        buildConfigField("String", "MODEL_NAME", "\"$modelName\"")
        buildConfigField("long", "MODEL_SIZE", "451279680L")
        buildConfigField("String", "MODEL_SHA256", "\"$modelSha\"")
        buildConfigField("String", "MODEL_URL_BASE", "\"$modelBase\"")
        buildConfigField("String", "ALIGNER_NAME", "\"aligner-int8.tflite\"")
        buildConfigField("long", "ALIGNER_SIZE", "150848176L")
        buildConfigField("String", "ALIGNER_SHA256", "\"$alignerSha\"")
        buildConfigField("String", "ALIGNER_URL", "\"$alignerUrl\"")
    }
    packaging { jniLibs.keepDebugSymbols += "**/*.so" }
    buildFeatures { buildConfig = true }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

}
kotlin {
    compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) }
}
dependencies {
    implementation("com.google.ai.edge.litert:litert:2.2.0")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
}

val requireNativeLibraries by tasks.registering {
    doLast {
        check(fileTree("src") { include("**/assets/**/*.tflite", "**/assets/**/*.litertlm") }.isEmpty) {
            "Keep model files out of APK assets. Stage them in private storage or download them on launch."
        }
        for (asset in listOf("alignment.json", "mel.bin")) {
            check(file("src/main/assets/$asset").length() > 0) { "Missing $asset. Restore it from the sample." }
        }
        for (name in listOf("libtalk_rehearsal.so", "libwebgpu_dawn.so")) {
            val library = file("src/main/jniLibs/arm64-v8a/$name")
            check(library.isFile && library.inputStream().use { it.readNBytes(4).contentEquals(byteArrayOf(127, 69, 76, 70)) }) {
                "Missing native ELF $name. Run ./scripts/build-native.sh android first."
            }
        }
    }
}
tasks.matching { it.name == "packageDebug" || it.name == "packageRelease" }.configureEach {
    dependsOn(requireNativeLibraries)
}

tasks.withType<Test>().configureEach {
    testLogging { events("passed", "failed", "skipped", "standardOut") }
    System.getenv("FULL_MEL_DIR")?.let { inputs.dir(it) }
}
