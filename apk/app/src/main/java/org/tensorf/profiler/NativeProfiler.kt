package org.tensorf.profiler

import android.content.Context

object NativeProfiler {
    init { System.loadLibrary("tfprofile") }

    interface Listener {
        /** event: "start" | "end". Called on the profiling thread: post to the UI thread before touching views. */
        fun onStage(event: String, stage: String, status: String, seconds: Double, note: String)
    }

    /** Blocking (about 1.5-2.5 minutes). Returns the profile JSON with its scorecard and the client block. */
    external fun run(
        context: Context, scratchDir: String, sustained: Boolean, idlePowerW: Double,
        netOk: Boolean, netUp: Double, netDown: Double, netRtt: Double,
        meteredKnown: Boolean, metered: Boolean, netType: String,
        deviceIdleKnown: Boolean, deviceIdle: Boolean, clientJson: String, configPath: String, listener: Listener
    ): String
}
