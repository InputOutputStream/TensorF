package org.tensorf.profiler

import android.app.Activity
import android.os.*
import android.view.Gravity
import android.view.WindowManager
import android.widget.*
import org.json.JSONObject
import tensorf.profile.android.AndroidTelemetryCollector
import java.util.UUID

class MainActivity : Activity() {
    private val ui = Handler(Looper.getMainLooper())
    private lateinit var status: TextView
    private lateinit var bar: ProgressBar
    private lateinit var stages: LinearLayout
    private lateinit var result: TextView
    private lateinit var start: Button
    private val rows = HashMap<String, TextView>()
    private var t0 = 0L
    private var current = "…"
    private var running = false

    // Steps shown in the progress bar, in the order they happen.
    private val steps = listOf("idle_power", "network", "device", "memory", "capability", "parallel_scaling", "validation", "storage", "upload")

    override fun onCreate(b: Bundle?) {
        super.onCreate(b)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)   // the screen stays on: this is reflected in the energy numbers
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(32, 48, 32, 32) }
        root.addView(TextView(this).apply { text = "TensorF device profiling"; textSize = 22f })
        root.addView(TextView(this).apply {
            text = "Measures this phone's CPU, memory, storage, network to our server and thermal behaviour (about 2 minutes) " +
                   "and sends the result. Sent: hardware model, SoC, core/cache/RAM sizes, benchmark results, battery level and state, " +
                   "network type and measured speed. Never sent: MAC or IP addresses, location, contacts, files, accounts. " +
                   "Keep the phone plugged in and on Wi-Fi. The screen stays on during the run."
        })
        val consent = CheckBox(this).apply { text = "I agree to send these measurements" }
        start = Button(this).apply { text = "Start"; isEnabled = false }
        consent.setOnCheckedChangeListener { _, on -> start.isEnabled = on && !running }
        status = TextView(this).apply { textSize = 16f; setPadding(0, 24, 0, 8) }
        bar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply { max = steps.size * 100 }
        stages = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        result = TextView(this).apply { typeface = android.graphics.Typeface.MONOSPACE; setPadding(0, 24, 0, 0) }
        root.addView(consent); root.addView(start); root.addView(status); root.addView(bar); root.addView(stages); root.addView(result)
        setContentView(ScrollView(this).apply { addView(root) })
        showFacts()
        start.setOnClickListener { begin() }
        flushOutbox()
    }

    private fun showFacts() {
        val am = getSystemService(ACTIVITY_SERVICE) as android.app.ActivityManager
        val mi = android.app.ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
        val soc = if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else Build.HARDWARE
        status.text = "${Build.MANUFACTURER} ${Build.MODEL} · $soc · ${Runtime.getRuntime().availableProcessors()} cores · RAM ${mi.totalMem shr 20} MB (free ${mi.availMem shr 20} MB)"
    }

    private fun begin() {
        running = true; start.isEnabled = false; stages.removeAllViews(); rows.clear(); result.text = ""
        t0 = SystemClock.elapsedRealtime(); tick()
        Thread { try { runAll() } catch (e: Throwable) { ui.post { status.text = "Failed: ${e.message}"; running = false } } }.start()
    }

    private fun tick() { if (!running) return
        status.text = "Running: $current · ${(SystemClock.elapsedRealtime() - t0) / 1000} s"
        ui.postDelayed({ tick() }, 500) }

    private fun mark(step: String, text: String, fraction: Int = 0) = ui.post {
        current = step
        val idx = steps.indexOf(step).coerceAtLeast(0)
        bar.progress = idx * 100 + fraction
        val row = rows.getOrPut(step) { TextView(this).also { stages.addView(it) } }
        row.text = text
    }

    private fun runAll() {
        val col = AndroidTelemetryCollector(this)
        // 1. idle power: 10 s of nothing, screen on, so the run can be reported as a difference
        mark("idle_power", "▶ idle power (10 s, do not touch)")
        val s0 = col.collect(); Thread.sleep(10_000); val s1 = col.collect()
        val dt = (s1.capturedElapsedRealtimeMs - s0.capturedElapsedRealtimeMs) / 1000.0
        val dn = (s0.batteryEnergyCounterNwh - s1.batteryEnergyCounterNwh).toDouble()
        val idleW = if (s0.batteryEnergyCounterNwh >= 0 && s1.batteryEnergyCounterNwh >= 0 && dn > 0 && dt > 5) dn * 1e-9 * 3600 / dt else Double.NaN
        mark("idle_power", "✓ idle power " + (if (idleW.isNaN()) "unavailable (charging or no energy counter)" else "%.2f W".format(idleW)))
        // 2. network against the collector
        mark("network", "▶ network to server")
        val net = NetworkProbe.run(this, BuildConfig.COLLECTOR_URL)
        mark("network", if (net.ok) "✓ network ${net.type}: ↑ %.1f ↓ %.1f Mbit/s, rtt %.0f ms".format(net.upMbps, net.downMbps, net.rttMs) else "✗ server unreachable (result will be queued)")
        // 3. native profile with live stage events
        val listener = object : NativeProfiler.Listener {
            override fun onStage(event: String, stage: String, status: String, seconds: Double, note: String) {
                if (stage !in steps) return
                if (event == "start") mark(stage, "▶ $stage")
                else mark(stage, (if (status == "ok") "✓ " else "• ") + "$stage  $status  %.1f s  $note".format(seconds), 100)
            }
        }
        val uploadId = UUID.randomUUID().toString()
        val client = JSONObject().put("upload_id", uploadId).put("install_id", installId()).put("app_version", "0.1")
            .put("model", "${Build.MANUFACTURER} ${Build.MODEL}").put("os", "Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})")
            .put("consent_version", 1).put("screen_on", true).put("network", JSONObject().put("type", net.type).put("measured", net.ok)).toString()
        val json = NativeProfiler.run(this, cacheDir.absolutePath, true, idleW, net.ok, net.upMbps, net.downMbps, net.rttMs,
            net.meteredKnown, net.metered, net.type, false, false, client, bundledConfig(), listener)
        // 4. show scores, then upload (durable outbox, idempotent)
        ui.post { result.text = render(json) }
        mark("upload", "▶ uploading")
        val up = Uploader(this, BuildConfig.COLLECTOR_URL, BuildConfig.UPLOAD_TOKEN)
        up.enqueue(uploadId, json)
        val sent = up.flush()
        mark("upload", if (up.pending() == 0) "✓ uploaded" else "• saved, will retry on next launch (${up.pending()} pending)", 100)
        ui.post { running = false; status.text = "Done in ${(SystemClock.elapsedRealtime() - t0) / 1000} s"; bar.progress = bar.max }
    }

    private fun flushOutbox() = Thread {
        val up = Uploader(this, BuildConfig.COLLECTOR_URL, BuildConfig.UPLOAD_TOKEN)
        if (up.pending() > 0) { val n = up.flush(); if (n > 0) ui.post { Toast.makeText(this, "$n queued profile(s) uploaded", Toast.LENGTH_SHORT).show() } }
    }.start()

    /** tensorf.toml bundled into the APK assets by Gradle (same file and keys as on a PC); "" when none was bundled. */
    private fun bundledConfig(): String = try {
        val out = java.io.File(filesDir, "tensorf.toml")
        assets.open("tensorf.toml").use { i -> out.outputStream().use { o -> i.copyTo(o) } }
        out.absolutePath
    } catch (e: java.io.IOException) { "" }

    private fun installId(): String {
        val p = getSharedPreferences("tf", MODE_PRIVATE)
        return p.getString("install", null) ?: UUID.randomUUID().toString().also { p.edit().putString("install", it).apply() }
    }

    private fun render(json: String): String {
        val sc = JSONObject(json).optJSONObject("scorecard") ?: return "no scorecard"
        val sb = StringBuilder()
        val cls = sc.getJSONArray("classes")
        for (i in 0 until cls.length()) {
            val c = cls.getJSONObject(i)
            val s = if (c.has("score")) c.getDouble("score") else Double.NaN
            val bar = if (s.isNaN()) "· not measured" else "█".repeat(Math.round(s).toInt()) + "░".repeat(10 - Math.round(s).toInt()) + " %.1f".format(s)
            sb.append("%-9s %s\n".format(c.getString("name"), bar))
        }
        if (sc.has("overall")) sb.append("\noverall %.1f/10 (coverage %.0f%%)\n".format(sc.getDouble("overall"), sc.getDouble("overall_coverage") * 100))
        sb.append("eligible for training rounds: ${sc.getBoolean("eligible")}")
        return sb.toString()
    }
}
