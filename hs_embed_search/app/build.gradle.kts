plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}
val tokenizer = providers.gradleProperty("search.tokenizer")
android {
    namespace = "com.johnrocky.documentsearch"
    buildFeatures { buildConfig = true }
    compileSdk = 35
    buildToolsVersion = "35.0.0"
    defaultConfig {
        applicationId = "com.johnrocky.documentsearch"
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
    testOptions.unitTests.isIncludeAndroidResources = true
    testOptions.unitTests.all {
        it.systemProperty("robolectric.dependency.repo.url", "https://repo.maven.apache.org/maven2")
        it.systemProperty("search.tokenizer", tokenizer.orNull ?: file("build/test-model/tokenizer.json").absolutePath)
        it.systemProperty("search.examples", file("src/main/assets/documents.tsv").absolutePath)
        it.inputs.file(tokenizer.orNull ?: file("build/test-model/tokenizer.json"))
        it.inputs.file(file("src/main/assets/documents.tsv"))
        it.maxHeapSize = "1g"
        it.testLogging { events("passed", "failed", "skipped"); showStandardStreams = true }
    }
}
kotlin.compilerOptions {
    jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    freeCompilerArgs.add("-Xskip-metadata-version-check")
}
dependencies {
    implementation("com.google.ai.edge.litert:litert:2.3.0")
    implementation("com.google.code.gson:gson:2.11.0")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.robolectric:robolectric:4.14.1")
}
