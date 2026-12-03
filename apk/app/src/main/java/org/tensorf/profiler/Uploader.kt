package org.tensorf.profiler

import android.content.Context
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

/** Durable outbox: a profile is written to disk first, deleted only after the server acknowledged it.
 *  The server is idempotent on client.upload_id, so a retry after a lost response never duplicates a row. */
class Uploader(ctx: Context, private val base: String, private val token: String) {
    private val dir = File(ctx.filesDir, "outbox").apply { mkdirs() }

    fun enqueue(uploadId: String, json: String) { File(dir, "$uploadId.json").writeText(json) }
    fun pending(): Int = dir.listFiles { f -> f.name.endsWith(".json") }?.size ?: 0

    /** Returns how many files were delivered. Up to 3 attempts per file with 2 s / 4 s backoff. */
    fun flush(): Int {
        var sent = 0
        for (f in dir.listFiles { x -> x.name.endsWith(".json") }.orEmpty()) {
            var ok = false
            for (attempt in 0 until 3) {
                if (post(f.readBytes())) { ok = true; break }
                Thread.sleep(2000L shl attempt)
            }
            if (ok) { f.delete(); sent++ } else break      // offline: keep the rest for the next launch
        }
        return sent
    }

    private fun post(body: ByteArray): Boolean = try {
        val c = URL("$base/api/profiles").openConnection() as HttpURLConnection
        c.connectTimeout = 8000; c.readTimeout = 15000; c.requestMethod = "POST"; c.doOutput = true
        c.setRequestProperty("Content-Type", "application/json")
        if (token.isNotEmpty()) c.setRequestProperty("Authorization", "Bearer $token")
        c.setFixedLengthStreamingMode(body.size)
        c.outputStream.use { it.write(body) }
        c.responseCode in 200..201
    } catch (e: Exception) { false }
}
