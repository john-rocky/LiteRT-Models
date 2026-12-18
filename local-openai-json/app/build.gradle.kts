plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
    id("org.jetbrains.kotlin.plugin.serialization")
}

android {
    namespace = "io.github.johnrocky.localjson"
    compileSdk = 36
    defaultConfig {
        applicationId = "io.github.johnrocky.localjson"
        minSdk = 31
        targetSdk = 36
        versionCode = 1
        versionName = "0.1"
    }
    buildFeatures { compose = true }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    packaging.resources {
        // Several Jackson components ship the same license and service paths.
        merges += setOf("META-INF/LICENSE*", "META-INF/NOTICE*", "META-INF/services/**")
        excludes += setOf("META-INF/versions/**/module-info.class", "META-INF/INDEX.LIST")
    }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2026.02.00"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.activity:activity-compose:1.12.1")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.10.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.11.0")
    implementation("com.openai:openai-java:5.4.0")
    implementation("com.google.ai.edge.litertlm:litertlm-android:0.20.1")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.13.0")
    implementation("io.ktor:ktor-server-cio:3.2.4")
}
