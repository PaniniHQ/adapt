plugins {
    // AGP 9.x has built-in Kotlin support, so there's no separate
    // org.jetbrains.kotlin.android plugin to apply/version here.
    id("com.android.application") version "9.3.0" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.3.21" apply false
}
