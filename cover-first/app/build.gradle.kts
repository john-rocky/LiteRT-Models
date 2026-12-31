plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
}
android {
    namespace = "io.github.johnrocky.coverfirst"
    compileSdk = 35
    buildToolsVersion = "35.0.0"

    defaultConfig {
        applicationId = "io.github.johnrocky.coverfirst"
        minSdk = 31
        targetSdk = 35
        versionCode = 1
        versionName = "0.1"
        ndk { abiFilters += "arm64-v8a" }
    }
    androidResources { noCompress += listOf("tflite", "bin", "safetensors") }
    buildTypes {
        debug { ndk { abiFilters += "x86_64" } } // for the emulator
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
// The model files are not in this repository: get_models.sh puts them here.
if (!providers.gradleProperty("noModels").isPresent) {
    val assets = file("src/main/assets")
    tasks.named("preBuild") {
        doFirst {
            assets.resolve("model_sizes.txt").forEachLine { line ->
                val (size, name) = line.split(' ')
                val model = assets.resolve("models/$name")
                check(model.isFile && model.length() > 0 && (size == "0" || model.length() == size.toLong())) {
                    "Missing or incomplete $name. Run get_models.sh first."
                }
            }
        }
    }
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
