plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}
val generated = layout.buildDirectory.dir("generated/fluid")
android {
    namespace = "com.fluidspeech.demo"
    compileSdk = 36
    ndkVersion = "29.0.14206865"
    defaultConfig {
        applicationId = "com.fluidspeech.demo"
        minSdk = 31
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
        ndk { abiFilters += "arm64-v8a" }
    }
    System.getenv("FLUID_KEYSTORE")?.let { signingConfigs.getByName("debug").storeFile = file(it) }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    sourceSets["main"].jniLibs.srcDir(generated.map { it.dir("jni") })
    sourceSets["main"].assets.srcDir(generated.map { it.dir("assets") })
    packaging.jniLibs {
        useLegacyPackaging = true
        keepDebugSymbols += "**/libQnn*.so"
    }
}
kotlin { jvmToolchain(17) }
val nativeBuild by tasks.registering(Exec::class) {
    val ndk = System.getenv("ANDROID_NDK_HOME") ?: "${android.sdkDirectory}/ndk/${android.ndkVersion}"
    inputs.dir("src/main/cpp")
    inputs.file("../scripts/build_native.py")
    inputs.file("$ndk/source.properties")
    outputs.dir(generated)
    commandLine("python3", "../scripts/build_native.py", ndk, generated.get().asFile,
        layout.buildDirectory.dir("downloads").get().asFile)
}
tasks.named("preBuild") { dependsOn(nativeBuild) }

android.testOptions.unitTests.isIncludeAndroidResources = true
dependencies {
    implementation("androidx.recyclerview:recyclerview:1.4.0")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.robolectric:robolectric:4.16.1")
}
tasks.withType<Test>().configureEach {
    systemProperty("robolectric.dependency.repo.url", "https://repo.maven.apache.org/maven2")
    val renderDir = System.getenv("FLUID_RENDER_DIR") ?: layout.buildDirectory.dir("screenshots").get().asFile.absolutePath
    systemProperty("fluid.render.dir", renderDir)
    outputs.dir(renderDir)
    maxHeapSize = "1500m"
}
