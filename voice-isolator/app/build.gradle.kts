plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}
android {
    namespace = "com.voiceisolator"
    compileSdk = 36
    defaultConfig {
        applicationId = "com.voiceisolator"
        minSdk = 31
        targetSdk = 36
        versionCode = 2
        versionName = "0.2"
        ndk { abiFilters += "arm64-v8a" }
    }
    signingConfigs.getByName("debug") {
        System.getenv("VOICE_DEBUG_STORE")?.let { storeFile = file(it) }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    testOptions.unitTests.isIncludeAndroidResources = true
    testOptions.unitTests.all {
        it.systemProperty("robolectric.dependency.repo.url", "https://repo.maven.apache.org/maven2")
        System.getenv("VOICE_UI_DIR")?.let { dir -> it.outputs.dir(dir) }
        System.getenv("VOICE_SCENE_WAV")?.let { wav -> it.inputs.file(wav) }
        System.getenv("VOICE_SCENE_FIXTURE")?.let { dir ->
            it.inputs.files(file("$dir/scene-voice.wav"), file("$dir/scene-timing.json"))
        }
        it.maxHeapSize = "1g"
        it.testLogging.showStandardStreams = true
        for (name in listOf("VOICE_GOLDEN", "VOICE_INPUTS")) {
            System.getenv(name)?.let { path -> it.inputs.dir(path) }
        }
    }
    androidResources { noCompress += "wav" }
}
kotlin { jvmToolchain(17) }
dependencies {
    implementation("androidx.core:core:1.15.0")
    implementation(project(":host"))
    implementation("com.google.ai.edge.litert:litert:2.3.0")
    implementation("com.google.ai.edge.litert:litert-gpu:2.3.0")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.robolectric:robolectric:4.16.1")
}
// This app uses verified local model files and supplies its own download UI.
configurations.configureEach { exclude(group = "com.google.android.play", module = "ai-delivery") }
