# TensorF Profiler APK (large-scale profiling experiment)

One screen: consent -> idle power (10 s) -> network probe against the collector -> TensorF profile with live stage list ->
scores -> upload. The profile is written to an outbox first and deleted only after the server acknowledges it; the server
ignores duplicates (`client.upload_id`), so retries are safe.

## Server (do this first)
```sh
# three secrets, generated once, kept out of git. Sample output shown after each.
export TENSORF_COLLECTOR_TOKEN=$(openssl rand -hex 24)          # admin: read data         e.g. 5d0e91c3a47b2f68e1b9c0d4a7f35286b19e4c07d2a8f531
export TENSORF_COLLECTOR_UPLOAD_TOKEN=$(openssl rand -hex 24)   # write-only: goes in the APK  e.g. 9f2c4e7a1b3d58606d1e0a77c4b92f13c0aa5e81d7f2b640
export TENSORF_COLLECTOR_SALT=$(openssl rand -hex 16)           # hashes install ids        e.g. 7a1c0e93b5d24f68a09e1c3d7b4f2a65
python3 tools/profile_collector/collector.py --bind 0.0.0.0 --port 8088 --db profiles.sqlite
curl -s http://localhost:8088/api/ping                            # -> {}
```
Ports/paths can also live in `tensorf.toml` ([collector] section, see docs/CONFIG.md); tokens never.

## Build the APK
```sh
cd apk
gradle wrapper --gradle-version 8.7          # once (needs a system gradle), or just open apk/ in Android Studio
echo "sdk.dir=$HOME/Android/Sdk" > local.properties
./gradlew assembleDebug \
  -PcollectorUrl=http://192.168.1.50:8088 \
  -PuploadToken=9f2c4e7a1b3d58606d1e0a77c4b92f13c0aa5e81d7f2b640
adb install -r app/build/outputs/apk/debug/app-debug.apk
```
`collectorUrl` may be omitted when `tensorf.toml` has `[collector] url`; the file is also bundled into the app (profiler budgets, score gates).
Values (replace with yours; do not type the `<...>` placeholders, zsh treats `<` as a redirect):
| collectorUrl | when |
|---|---|
| `http://192.168.1.50:8088` | laptop and phone on the same Wi-Fi (your laptop's LAN IP; cleartext allowed automatically) |
| `http://127.0.0.1:8088` | phone on USB: run `adb reverse tcp:8088 tcp:8088` first |
| `https://collector.example.org` | real deployment behind TLS |

`assembleDebug` installs directly; `assembleRelease` produces an UNSIGNED apk that Android refuses until you add a signing
config. The native library is built `-DCMAKE_BUILD_TYPE=Release` in both, so measurements are optimised-build numbers.
NDK: defaults to 29.0.14206865; use `-PndkVersion=<your version>` if different (`ls $HOME/Android/Sdk/ndk`).

**Status: the native TU was syntax-checked on a host with the official `jni.h` and a stub for `sys/system_properties.h`;
the Gradle project, the Kotlin code and the on-device run were NOT built or executed here.** Expect to fix small build
issues (AGP/Kotlin versions) on the first build.

## Before running it on other people's phones
Participants need real informed consent (the screen text is a draft), a data-retention policy and a way to delete data by
install id; check the rules that apply to your institution and country. Collect with the phone charging on Wi-Fi: the
FL-style gates in the scorecard (charging, unmetered) exist because of that.
