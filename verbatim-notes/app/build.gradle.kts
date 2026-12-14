plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// The model bundle the app downloads: -PtranscribeModel=full (default) or nano.
data class ModelBundle(val label: String, val repo: String, val revision: String, val name: String, val size: Long, val sha256: String)
val modelBundles = mapOf(
    "full" to ModelBundle("Cohere Transcribe 2", "cohere-transcribe-2.0", "76358748ab497b6a4993d9c65cda3b18f442083d",
        "cohere-transcribe-2.0_int8.litertlm", 2150788112L, "dd5d4069a98165ddab85e21b7fc9fb21e6359b7c540c1f12f082c6e2315d9fe6"),
    "nano" to ModelBundle("Cohere Transcribe 2 Nano", "cohere-transcribe-2.0-nano", "f5426b1e94ab3f4db66fda8fcbe473b39b5b6e4a",
        "cohere-transcribe-2.0-nano_int8.litertlm", 451279680L, "728798b83f9c634cc300f91ba3c105fdf6a3f83e0f0194d4ddfcd7bee1d6d299"),
)
val choice = (findProperty("transcribeModel") as String?) ?: "full"
val model = requireNotNull(modelBundles[choice]) { "transcribeModel must be one of ${modelBundles.keys}" }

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
        // The nano build installs beside the full one, as its own app.
        if (choice == "nano") applicationIdSuffix = ".nano"
        ndk { abiFilters += "arm64-v8a" }
        buildConfigField("String", "MODEL_LABEL", "\"${model.label}\"")
        buildConfigField("String", "MODEL_NAME", "\"${model.name}\"")
        buildConfigField("long", "MODEL_SIZE", "${model.size}L")
        buildConfigField("String", "MODEL_SHA256", "\"${model.sha256}\"")
        buildConfigField("String", "MODEL_URL_BASE",
            "\"https://huggingface.co/litert-community/${model.repo}/resolve/${model.revision}/\"")
    }
    buildFeatures { buildConfig = true }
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
