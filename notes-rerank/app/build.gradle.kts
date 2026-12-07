plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}
val models = providers.environmentVariable("NOTES_MODELS").orElse(rootProject.file("build/models").absolutePath)
val hostPython = providers.environmentVariable("NOTES_PYTHON")
android {
    namespace = "com.johnrocky.notesrerank"
    buildFeatures { buildConfig = true }
    compileSdk = 36
    buildToolsVersion = "36.0.0"
    defaultConfig {
        applicationId = "com.johnrocky.notesrerank"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
        ndk { abiFilters += "arm64-v8a" }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    signingConfigs.getByName("debug") {
        System.getenv("NOTES_DEBUG_KEYSTORE")?.let { storeFile = file(it) }
    }
    testOptions.unitTests.isIncludeAndroidResources = true
    testOptions.unitTests.all {
        it.systemProperty("robolectric.dependency.repo.url", "https://repo.maven.apache.org/maven2")
        it.systemProperty("notes.models", models.get())
        it.systemProperty("notes.assets", file("src/main/assets").absolutePath)
        it.systemProperty("notes.output", file("build/reports/parity").absolutePath)
        it.systemProperty("notes.driver", rootProject.file("tools/host_graph.py").absolutePath)
        it.systemProperty("notes.python", hostPython.orNull ?: "")
        it.inputs.dir(models)
        it.inputs.dir(file("src/main/assets"))
        it.inputs.file(rootProject.file("tools/host_graph.py"))
        it.maxHeapSize = "1g"
        it.testLogging { events("passed", "failed", "skipped"); showStandardStreams = true }
    }
}
kotlin.compilerOptions {
    jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    freeCompilerArgs.add("-Xskip-metadata-version-check")
}
dependencies {
    implementation("com.google.ai.edge.litert:litert:2.3.0") {
        exclude(group = "com.google.android.play", module = "ai-delivery")
    }
    implementation("com.google.code.gson:gson:2.11.0")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.robolectric:robolectric:4.14.1")
}
