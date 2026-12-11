plugins {
  id("com.android.application")
  id("org.jetbrains.kotlin.android")
}

android {
  namespace = "io.github.johnrocky.litert.formulareader"
  compileSdk = 36

  defaultConfig {
    applicationId = "io.github.johnrocky.litert.formulareader"
    minSdk = 33
    targetSdk = 36
    versionCode = 2
    versionName = "0.2"
    ndk { abiFilters += "arm64-v8a" }
  }

  testOptions.unitTests.isIncludeAndroidResources = true
  testOptions.unitTests.all {
    it.systemProperty("robolectric.dependency.repo.url", "https://repo.maven.apache.org/maven2")
    it.maxHeapSize = "1g"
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
  implementation(project(":core"))
  implementation("androidx.core:core:1.16.0")
  implementation("androidx.exifinterface:exifinterface:1.4.1")
  implementation("com.google.ai.edge.litertlm:litertlm-android:0.20.1") {
    exclude(group = "com.google.android.play", module = "ai-delivery")
  }
  testImplementation("junit:junit:4.13.2")
  testImplementation("org.robolectric:robolectric:4.16.1")
}
