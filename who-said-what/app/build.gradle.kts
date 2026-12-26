plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
}
android {
    namespace = "io.github.johnrocky.whosaidwhat"
    compileSdk = 35
    buildToolsVersion = "35.0.0"

    defaultConfig {
        applicationId = "io.github.johnrocky.whosaidwhat"
        minSdk = 31
        targetSdk = 35
        versionCode = 1
        versionName = "0.1"
        ndk { abiFilters += if (project.hasProperty("emulator")) "x86_64" else "arm64-v8a" }
    }
    androidResources { if (project.hasProperty("light")) ignoreAssetsPattern = "models" }
    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}
// The model files are not in this repository: get_models.sh puts them here. -Plight builds without them, for tests that push them to the phone.
tasks.named("preBuild") {
    val assets = file("src/main/assets")
    val light = project.hasProperty("light")
    doFirst { check(light || assets.resolve("models/nemotron_asr_conformer_f16_cpu.tflite").isFile) { "No model files in $assets. Run get_models.sh first." } }
}
kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
        // LiteRT 2.3.0 carries newer Kotlin metadata.
        freeCompilerArgs.add("-Xskip-metadata-version-check")
    }
}
dependencies {
    implementation(libs.litert)
    implementation(libs.androidx.activity.ktx)
    // Pins Fragment >= 1.3.0 for the Activity Result API (lint InvalidFragmentVersionForActivityResult).
    implementation(libs.androidx.fragment)
    testImplementation(libs.junit)
    testImplementation("org.json:json:20240303")
}
