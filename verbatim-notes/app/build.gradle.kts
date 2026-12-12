plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.talkrehearsal.demo"
    compileSdk = 36
    ndkVersion = "29.0.14206865"
    defaultConfig {
        applicationId = "com.talkrehearsal.demo"
        minSdk = 31
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
        ndk { abiFilters += "arm64-v8a" }
    }
    signingConfigs.getByName("debug") {
        storeFile = rootProject.file(".native/debug.keystore")
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}
dependencies { testImplementation("junit:junit:4.13.2") }

val requireNativeLibraries by tasks.registering {
    doLast {
        for (name in listOf("libtalk_rehearsal.so", "libwebgpu_dawn.so")) {
            val library = file("src/main/jniLibs/arm64-v8a/$name")
            check(library.isFile && library.inputStream().use { it.readNBytes(4).contentEquals(byteArrayOf(127, 69, 76, 70)) }) {
                "Missing native ELF $name. Run ./scripts/build-native.sh android first."
            }
        }
    }
}
tasks.matching { it.name == "packageDebug" || it.name == "packageRelease" }.configureEach {
    dependsOn(requireNativeLibraries)
}
