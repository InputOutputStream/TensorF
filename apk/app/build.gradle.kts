plugins { id("com.android.application"); id("org.jetbrains.kotlin.android") }

// One configuration file: tensorf.toml at the repository root is bundled as an asset, and [collector] url is the default
// collectorUrl (-PcollectorUrl still wins). Tokens are never read from the file: -PuploadToken or TENSORF_COLLECTOR_UPLOAD_TOKEN.
val tensorfToml = file("../../tensorf.toml")
fun tomlValue(section: String, key: String): String? {
    if (!tensorfToml.exists()) return null
    var sec = ""
    for (raw in tensorfToml.readLines()) {
        val l = raw.substringBefore('#').trim()
        if (l.startsWith("[") && l.endsWith("]")) { sec = l.substring(1, l.length - 1).trim(); continue }
        if (sec == section && l.startsWith("$key") && l.contains("=")) return l.substringAfter("=").trim().trim('"')
    }
    return null
}
val collectorUrlValue = (project.findProperty("collectorUrl") as String?) ?: tomlValue("collector", "url") ?: "http://10.0.2.2:8088"
val uploadTokenValue = (project.findProperty("uploadToken") as String?) ?: System.getenv("TENSORF_COLLECTOR_UPLOAD_TOKEN") ?: ""
android {
    namespace = "org.tensorf.profiler"
    compileSdk = 34
    ndkVersion = (project.findProperty("ndkVersion") as String?) ?: "29.0.14206865"   // override: -PndkVersion=26.3.11579264
    defaultConfig {
        applicationId = "org.tensorf.profiler"
        minSdk = 24; targetSdk = 34; versionCode = 1; versionName = "0.1"
        ndk { abiFilters += listOf("arm64-v8a") }
        externalNativeBuild { cmake { cppFlags += "-std=c++20"; arguments += listOf("-DCMAKE_BUILD_TYPE=Release", "-DANDROID_STL=c++_shared") } }  // Release even for debug builds: the numbers must be optimised-build numbers
        buildConfigField("String", "COLLECTOR_URL", "\"$collectorUrlValue\"")
        buildConfigField("String", "UPLOAD_TOKEN", "\"$uploadTokenValue\"")
        manifestPlaceholders["cleartext"] = if (collectorUrlValue.startsWith("https")) "false" else "true"
    }
    buildFeatures { buildConfig = true }
    externalNativeBuild { cmake { path = file("src/main/cpp/CMakeLists.txt") } }
    sourceSets["main"].java.srcDir("../../include/Profiler/platform/android")
    sourceSets["main"].assets.srcDir(layout.buildDirectory.dir("generated/tensorfConfig"))   // AndroidTelemetryCollector.kt (package tensorf.profile.android)
    compileOptions { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
    kotlinOptions { jvmTarget = "17" }
}

// Bundle tensorf.toml (if present) as an asset.
val bundleConfig = tasks.register<Copy>("bundleTensorfConfig") {
    from(tensorfToml.parentFile) { include("tensorf.toml") }
    into(layout.buildDirectory.dir("generated/tensorfConfig"))
}
tasks.matching { it.name.startsWith("merge") && it.name.endsWith("Assets") }.configureEach { dependsOn(bundleConfig) }
