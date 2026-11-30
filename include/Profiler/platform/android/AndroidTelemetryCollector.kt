package tensorf.profile.android

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock

/**
 * Android framework-side telemetry. The host app should translate this snapshot into
 * tensorf::profile::android::RuntimeTelemetry through its JNI adapter and install that
 * adapter as ProfileOptions::android_runtime_collector.
 *
 * ACCESS_NETWORK_STATE is required for link metadata. TrafficStats may return -1 on
 * unsupported devices. Link bandwidth is the OS-advertised link capability, not a
 * throughput benchmark; throughput is calculated from successive byte-counter snapshots.
 */
class AndroidTelemetryCollector(private val context: Context) {
    data class Snapshot(
        val capturedElapsedRealtimeMs: Long,
        val batteryLevelPct: Int,
        val batteryVoltageMv: Int,
        val batteryCurrentUa: Int,
        val batteryChargeCounterUah: Long,
        val batteryEnergyCounterNwh: Long,
        val batteryState: String,
        val thermalStatus: String,
        val activeNetworkType: String,
        val localIp: String,
        val macAddress: String,
        val downstreamBandwidthKbps: Int,
        val upstreamBandwidthKbps: Int,
        val uidRxBytes: Long,
        val uidTxBytes: Long,
        val totalRxBytes: Long,
        val totalTxBytes: Long,
        val appRssBytes: Long,
        val appPssBytes: Long,
        val appHeapUsedBytes: Long,
        val appHeapLimitBytes: Long,
        val appProcessCount: Int,
        val appThreadCount: Int,
        val unavailableMetrics: List<String> = listOf(
            "last full-charge timestamp and charge history are not exposed by public Android APIs",
            "stable hardware MAC address may be hidden or randomized by Android",
            "system-wide process enumeration is restricted; process count is limited to visible processes for this UID"
        )
    )

    fun collect(): Snapshot {
        val batteryManager = context.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
        val battery = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = battery?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = battery?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
        val pct = if (level >= 0 && scale > 0) (level * 100) / scale else -1
        val voltage = battery?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, -1) ?: -1
        val status = battery?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        val batteryState = when (status) {
            BatteryManager.BATTERY_STATUS_CHARGING -> "charging"
            BatteryManager.BATTERY_STATUS_FULL -> "full"
            BatteryManager.BATTERY_STATUS_DISCHARGING -> "discharging"
            BatteryManager.BATTERY_STATUS_NOT_CHARGING -> "not_charging"
            else -> "unknown"
        }

        fun batteryProperty(id: Int): Long {
            return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.LOLLIPOP)
                batteryManager.getLongProperty(id).takeIf { it >= 0 } ?: -1L else -1L
        }
        val currentUa = batteryProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW).coerceIn(Int.MIN_VALUE.toLong(), Int.MAX_VALUE.toLong()).toInt()
        val chargeUah = batteryProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER)
        val energyNwh = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.LOLLIPOP)
            batteryProperty(BatteryManager.BATTERY_PROPERTY_ENERGY_COUNTER) else -1L

        val power = context.getSystemService(Context.POWER_SERVICE) as PowerManager
        val thermal = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            when (power.currentThermalStatus) {
                PowerManager.THERMAL_STATUS_NONE -> "none"
                PowerManager.THERMAL_STATUS_LIGHT -> "light"
                PowerManager.THERMAL_STATUS_MODERATE -> "moderate"
                PowerManager.THERMAL_STATUS_SEVERE -> "severe"
                PowerManager.THERMAL_STATUS_CRITICAL -> "critical"
                PowerManager.THERMAL_STATUS_EMERGENCY -> "emergency"
                PowerManager.THERMAL_STATUS_SHUTDOWN -> "shutdown"
                else -> "unknown"
            }
        } else "unsupported_before_api_29"

        val connectivity = context.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val network = connectivity.activeNetwork
        val caps = if (network != null) connectivity.getNetworkCapabilities(network) else null
        val linkProperties = if (network != null) connectivity.getLinkProperties(network) else null
        val localIp = linkProperties?.linkAddresses?.firstOrNull()?.address?.hostAddress ?: ""
        // Android 10+ restricts access to stable hardware MAC addresses; return unavailable rather than infer it.
        val macAddress = ""
        val networkType = when {
            caps == null -> "none"
            caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) -> "wifi"
            caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) -> "cellular"
            caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET) -> "ethernet"
            caps.hasTransport(NetworkCapabilities.TRANSPORT_BLUETOOTH) -> "bluetooth"
            else -> "other"
        }

        val uid = Process.myUid()
        val uidRx = android.net.TrafficStats.getUidRxBytes(uid)
        val uidTx = android.net.TrafficStats.getUidTxBytes(uid)
        val totalRx = android.net.TrafficStats.getTotalRxBytes()
        val totalTx = android.net.TrafficStats.getTotalTxBytes()
        val memory = Debug.MemoryInfo()
        Debug.getMemoryInfo(memory)
        val appRssBytes = try {
            java.io.File("/proc/self/status").useLines { lines ->
                val line = lines.firstOrNull { it.startsWith("VmRSS:") }
                line?.trim()?.split(Regex("\\s+"))?.getOrNull(1)?.toLongOrNull()?.times(1024L) ?: 0L
            }
        } catch (_: Exception) { 0L }
        val runtime = Runtime.getRuntime()
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val running = am.runningAppProcesses?.count { it.uid == uid } ?: -1

        return Snapshot(
            capturedElapsedRealtimeMs = SystemClock.elapsedRealtime(),
            batteryLevelPct = pct,
            batteryVoltageMv = voltage,
            batteryCurrentUa = currentUa,
            batteryChargeCounterUah = chargeUah,
            batteryEnergyCounterNwh = energyNwh,
            batteryState = batteryState,
            thermalStatus = thermal,
            activeNetworkType = networkType,
            localIp = localIp,
            macAddress = macAddress,
            downstreamBandwidthKbps = caps?.linkDownstreamBandwidthKbps ?: -1,
            upstreamBandwidthKbps = caps?.linkUpstreamBandwidthKbps ?: -1,
            uidRxBytes = uidRx,
            uidTxBytes = uidTx,
            totalRxBytes = totalRx,
            totalTxBytes = totalTx,
            appRssBytes = appRssBytes,
            appPssBytes = memory.totalPss.toLong() * 1024L,
            appHeapUsedBytes = runtime.totalMemory() - runtime.freeMemory(),
            appHeapLimitBytes = runtime.maxMemory(),
            appProcessCount = running,
            appThreadCount = java.io.File("/proc/self/task").list()?.size ?: -1
        )
    }
}
