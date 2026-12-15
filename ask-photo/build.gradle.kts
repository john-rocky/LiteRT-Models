// AGP's built-in Kotlin needs to read the Kotlin 2.4 metadata in the LiteRT-LM AAR.
buildscript {
    repositories { mavenCentral() }
    dependencies { classpath("org.jetbrains.kotlin:kotlin-gradle-plugin:2.4.0") }
}

plugins {
    id("com.android.application") version "9.3.1" apply false
}
