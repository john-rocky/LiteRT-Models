package io.github.johnrocky.localjson

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.IBinder
import io.ktor.server.cio.CIO
import io.ktor.server.engine.embeddedServer
import java.net.BindException
import java.time.LocalTime
import java.time.format.DateTimeFormatter
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update

const val HOST = "127.0.0.1"
private const val DEFAULT_PORT = 8080
private const val LAST_PORT = 65535
private const val CHANNEL_ID = "local_server"
private const val FOREGROUND_ID = 10
private const val FAILURE_ID = 11

data class ServerStatus(
    val port: Int = DEFAULT_PORT,
    val on: Boolean = false,
    val working: Boolean = false,
    val error: String? = null,
) {
    val url get() = "http://$HOST:$port"
}

object ServerState {
    val status = MutableStateFlow(ServerStatus())
    val log = MutableStateFlow<List<String>>(emptyList())
    private val clock = DateTimeFormatter.ofPattern("HH:mm:ss")

    fun record(port: Int, path: String, code: Int?) {
        val line = "${LocalTime.now().format(clock)} :$port $path ${code ?: "closed"}"
        log.update { (listOf(line) + it).take(20) }
    }

    fun start(context: Context) {
        if (!ModelStore.isReady || status.value.on || status.value.working) return
        status.value = ServerStatus(working = true)
        try {
            context.startForegroundService(Intent(context, ApiService::class.java))
        } catch (failure: Exception) {
            status.value = ServerStatus(error = failure.description())
        }
    }

    fun stop(context: Context) {
        status.value = status.value.copy(on = false, working = true)
        if (!context.stopService(Intent(context, ApiService::class.java))) status.value = ServerStatus()
    }
}

class ApiService : Service() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO + CoroutineExceptionHandler { _, error ->
        if (!error.isPortInUse()) android.util.Log.e("LocalJsonApi", "CIO server error", error)
    })
    private val notifications by lazy { getSystemService(NotificationManager::class.java)!! }
    private var serverJob: Job? = null

    override fun onBind(intent: Intent?): IBinder? = null

    private fun notification(text: String, ongoing: Boolean) = Notification.Builder(this, CHANNEL_ID)
        .setContentTitle("Local JSON API")
        .setContentText(text)
        .setSmallIcon(android.R.drawable.stat_notify_sync)
        .setOnlyAlertOnce(true)
        .setOngoing(ongoing)
        .setContentIntent(PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE,
        ))
        .build()

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (serverJob?.isActive == true) return START_NOT_STICKY
        if (!ModelStore.isReady) {
            ServerState.status.value = ServerStatus()
            stopSelf(startId)
            return START_NOT_STICKY
        }
        try {
            notifications.createNotificationChannel(
                NotificationChannel(CHANNEL_ID, "Local server", NotificationManager.IMPORTANCE_LOW).apply {
                    setSound(null, null)
                    enableVibration(false)
                },
            )
            notifications.cancel(FAILURE_ID)
            startForeground(FOREGROUND_ID, notification("Starting server…", true))
        } catch (failure: Exception) {
            ServerState.status.value = ServerStatus(error = failure.description())
            stopSelf(startId)
            return START_NOT_STICKY
        }

        serverJob = scope.launch {
            var port = DEFAULT_PORT
            try {
                while (true) {
                    try {
                        serve(port)
                    } catch (failure: Throwable) {
                        if (!isActive || !failure.isPortInUse() || port == LAST_PORT) throw failure
                        port++
                    }
                }
            } catch (failure: Throwable) {
                if (isActive) {
                    val detail = if (failure.isPortInUse()) {
                        "No free server port starting at $DEFAULT_PORT"
                    } else {
                        "Server failed: ${failure.description()}"
                    }
                    withContext(Dispatchers.Main) {
                        stopForeground(STOP_FOREGROUND_REMOVE)
                        runCatching { notifications.notify(FAILURE_ID, notification(detail, false)) }
                        ServerState.status.value = ServerStatus(error = detail)
                        stopSelf(startId)
                    }
                }
            } finally {
                if (ServerState.status.value.error == null) ServerState.status.value = ServerStatus()
            }
        }
        return START_NOT_STICKY
    }

    private suspend fun serve(port: Int): Nothing {
        val server = scope.embeddedServer(CIO, host = HOST, port = port, watchPaths = emptyList()) {
            chatApi(this@ApiService.applicationContext)
        }
        try {
            // CIO reports a bind failure from startSuspend before the server is marked on.
            withTimeout(10_000) { server.startSuspend(wait = false) }
            withContext(Dispatchers.Main) {
                val ready = ServerStatus(port, on = true)
                ServerState.status.value = ready
                runCatching { notifications.notify(FOREGROUND_ID, notification("On · ${ready.url}", true)) }
            }
            awaitCancellation()
        } finally {
            runCatching { server.stop(0, 1500) }
        }
    }

    override fun onDestroy() {
        scope.cancel()
        stopForeground(STOP_FOREGROUND_REMOVE)
        super.onDestroy()
    }
}

private fun Throwable.isPortInUse(): Boolean = generateSequence(this) { it.cause }.any {
    it is BindException || it.message?.contains("EADDRINUSE") == true
}
