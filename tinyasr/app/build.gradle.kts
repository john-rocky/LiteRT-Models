plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.tinyasrlive"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.tinyasrlive"
        minSdk = 26
        targetSdk = 36
        versionCode = 3
        versionName = "1.2"
        ndk {
            abiFilters += setOf("arm64-v8a")
        }
    }

    buildTypes {
        release {
            // Android optimizes this build. The debug key signs it, so you can install it as it is.
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    packaging {
        jniLibs {
            useLegacyPackaging = true  // LiteRT loads the GPU library by its path.
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
        freeCompilerArgs.add("-Xskip-metadata-version-check")
    }
}

dependencies {
    implementation("com.google.ai.edge.litert:litert:2.5.0")
    implementation("com.google.ai.edge.litert:litert-gpu:2.5.0")
}
