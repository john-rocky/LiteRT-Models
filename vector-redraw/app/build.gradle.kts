plugins {
  id("com.android.application")
  id("org.jetbrains.kotlin.android")
}

android {
  namespace = "io.github.johnrocky.hfmodels.samples.unlimitedsvg"
  compileSdk = 36

  defaultConfig {
    applicationId = "io.github.johnrocky.hfmodels.samples.unlimitedsvg"
    minSdk = 33
    targetSdk = 36
    versionCode = 1
    versionName = "0.1"
    ndk { abiFilters += "arm64-v8a" }
  }

  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
  }
}

kotlin {
  compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) }
}

dependencies {
  implementation("com.google.ai.edge.litertlm:litertlm-android:0.20.1")
  implementation("androidx.core:core:1.13.1")
  testImplementation("junit:junit:4.13.2")
}
