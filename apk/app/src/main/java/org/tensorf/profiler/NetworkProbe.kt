package org.tensorf.profiler

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import java.net.HttpURLConnection
import java.net.URL

/** Measures the link to THE COLLECTOR (what a federated round would actually use), not the advertised link speed. */
object NetworkProbe {
    data class Result(val ok: Boolean, val upMbps: Double, val downMbps: Double, val rttMs: Double,
                      val meteredKnown: Boolean, val metered: Boolean, val type: String)

    fun run(ctx: Context, base: String): Result {
        val cm = ctx.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val caps = cm.getNetworkCapabilities(cm.activeNetwork)
        val type = when {
            caps == null -> "none"
            caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) -> "wifi"
            caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) -> "cellular"
            caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET) -> "ethernet"
            else -> "other"
        }
        val metered = cm.isActiveNetworkMetered
        return try {
            val rtts = (1..5).map { val t = System.nanoTime(); get("$base/api/ping").close(); (System.nanoTime() - t) / 1e6 }.sorted()
            val rtt = rtts[rtts.size / 2]
            val n = 6_000_000
            val t0 = System.nanoTime()
            var got = 0L
            get("$base/api/speed/down?bytes=$n").use { s -> val b = ByteArray(65536); while (true) { val r = s.read(b); if (r < 0) break; got += r } }
            val down = got * 8 / 1e6 / ((System.nanoTime() - t0) / 1e9)
            val up = upload("$base/api/speed/up", 3_000_000)
            Result(got == n.toLong(), up, down, rtt, true, metered, type)
        } catch (e: Exception) {
            Result(false, Double.NaN, Double.NaN, Double.NaN, true, metered, type)
        }
    }

    private fun get(url: String): java.io.InputStream {
        val c = URL(url).openConnection() as HttpURLConnection
        c.connectTimeout = 5000; c.readTimeout = 10000
        return c.inputStream
    }

    private fun upload(url: String, n: Int): Double {
        val c = URL(url).openConnection() as HttpURLConnection
        c.connectTimeout = 5000; c.readTimeout = 20000; c.requestMethod = "POST"; c.doOutput = true
        c.setFixedLengthStreamingMode(n)
        val buf = ByteArray(65536) { (it * 31).toByte() }
        val t0 = System.nanoTime()
        c.outputStream.use { o -> var left = n; while (left > 0) { val w = minOf(left, buf.size); o.write(buf, 0, w); left -= w } }
        c.inputStream.use { it.readBytes() }
        return n * 8 / 1e6 / ((System.nanoTime() - t0) / 1e9)
    }
}
