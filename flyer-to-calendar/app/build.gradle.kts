plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
}
android {
    namespace = "io.github.johnrocky.flyertocalendar"
    compileSdk = 35
    buildToolsVersion = "35.0.0"

    defaultConfig {
        applicationId = "io.github.johnrocky.flyertocalendar"
        minSdk = 31
        targetSdk = 35
        versionCode = 2
        versionName = "0.2"
        // -Pcpu: for an emulator, which has no GPU driver for the model. It takes the int4 file of the same model.
        buildConfigField("boolean", "CPU", project.hasProperty("cpu").toString())
        ndk { abiFilters += if (project.hasProperty("emulator")) "x86_64" else "arm64-v8a" }
    }
    buildFeatures { buildConfig = true }
    androidResources {
        noCompress += "litertlm"
        if (project.hasProperty("light")) ignoreAssetsPattern = "models"
    }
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
// The model is not in this repository: get_model.sh puts it here. -Plight builds without it, for tests that push it to the phone.
tasks.named("preBuild") {
    val assets = file("src/main/assets")
    val light = project.hasProperty("light")
    doFirst { check(light || assets.resolve("models/Ternary-Bonsai-2-2B_int2_gpu.litertlm").isFile) { "No model in $assets. Run get_model.sh first." } }
}
kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}
dependencies {
    implementation(libs.litertlm)
    implementation(libs.androidx.activity.ktx)
    // Pins Fragment >= 1.3.0 for the Activity Result API (lint InvalidFragmentVersionForActivityResult).
    implementation(libs.androidx.fragment)
    testImplementation(libs.junit)
}
