plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.johnrocky.photosearch"
    compileSdk = 36
    buildToolsVersion = "36.0.0"
    defaultConfig {
        applicationId = "com.johnrocky.photosearch"
        minSdk = 33
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
        ndk { abiFilters += "arm64-v8a" }
    }
    signingConfigs.getByName("debug") {
        System.getenv("PHOTO_KEYSTORE")?.let { storeFile = file(it) }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    testOptions.unitTests.isIncludeAndroidResources = true
    testOptions.unitTests.all {
        it.systemProperty("photo.work", System.getenv("PHOTO_WORK") ?: rootProject.file("build/parity").absolutePath)
        it.systemProperty("robolectric.dependency.repo.url", "https://repo.maven.apache.org/maven2")
        it.outputs.upToDateWhen { false }
        it.maxHeapSize = "2g"
        it.testLogging { events("passed", "failed"); showStandardStreams = true }
    }
}
kotlin.compilerOptions {
    jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    freeCompilerArgs.add("-Xskip-metadata-version-check")
}
dependencies {
    implementation("com.google.ai.edge.litert:litert:2.2.0") { exclude(group = "com.google.android.play", module = "ai-delivery") }
    implementation("com.google.code.gson:gson:2.11.0")
    implementation("androidx.recyclerview:recyclerview:1.3.2")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.robolectric:robolectric:4.14.1")
}

// Desktop entry point uses the app's compiled Frame and ranking functions.
val graphCheckLibraries by configurations.creating
dependencies {
    graphCheckLibraries(kotlin("stdlib"))
    graphCheckLibraries("com.google.code.gson:gson:2.11.0")
}
android.sourceSets.getByName("test").java.srcDir(rootProject.file("tools"))
tasks.register<JavaExec>("hostGraphCheck") {
    dependsOn("compileDebugUnitTestKotlin")
    classpath(files("build/tmp/kotlin-classes/debug","build/tmp/kotlin-classes/debugUnitTest"),graphCheckLibraries)
    mainClass.set("com.johnrocky.photosearch.GraphCheckKt")
    maxHeapSize = "1g"
    val work = System.getenv("PHOTO_WORK") ?: rootProject.file("build/parity").absolutePath
    if (providers.gradleProperty("rankOnly").isPresent) {
        args(work, "rank", file("src/main/assets/photos.tsv").absolutePath)
    } else {
        args(work, System.getenv("PHOTO_PYTHON") ?: "python3", rootProject.file("tools/host_graph.py").absolutePath,
            System.getenv("PHOTO_MODELS") ?: rootProject.file("build/models").absolutePath)
    }
}
