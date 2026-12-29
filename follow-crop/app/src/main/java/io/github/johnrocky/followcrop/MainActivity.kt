package io.github.johnrocky.followcrop

import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.view.WindowManager
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts.PickVisualMedia
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.layout.Box as Panel
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.ClipOp
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.media3.common.C
import androidx.media3.common.MediaItem
import androidx.media3.common.PlaybackException
import androidx.media3.common.Player
import androidx.media3.common.Tracks
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.ui.compose.PlayerSurface
import androidx.media3.ui.compose.state.rememberPresentationState
import kotlin.math.roundToInt
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.first

private val cat = Uri.parse("asset:///cat.mp4")
private val ground = Color(0xFF0F1418)
private const val SAVE = "Save the tall video"
private const val UNREADABLE = "This video could not be read."

@UnstableApi
class MainActivity : ComponentActivity() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val display = Handler(Looper.getMainLooper())
    private val picker = registerForActivityResult(PickVisualMedia()) { it?.let(::open) }
    private var source = cat
    private var generation by mutableIntStateOf(0)
    private var player by mutableStateOf<ExoPlayer?>(null)
    private var preview: FollowEffect? = null
    private var wide by mutableIntStateOf(0)
    private var crop = 0.0
    private var foreground = false
    private var about by mutableStateOf(false)
    private var ready by mutableStateOf(false)
    private var preparing: Job? = null
    private var tap by mutableStateOf<Tap?>(null)
    private var lost by mutableStateOf(false)
    private var followed by mutableStateOf(false) // a followed picture is on the screen
    private var canSave by mutableStateOf(false)
    private var firstFoundUs: Long? = null
    private val frames = mutableListOf<Frame>()
    private var initialDrops = 0
    private var finishingClip = false
    private var saving: Save? = null
    private var percent by mutableIntStateOf(0)

    var firstFrame = false
        private set
    var result by mutableStateOf<TallVideo?>(null)
        private set
    var saved by mutableStateOf<Uri?>(null)
        private set
    private var writing by mutableStateOf(false)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val bars = SystemBarStyle.dark(ground.toArgb())
        enableEdgeToEdge(bars, bars)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        receive(intent)
        prepareTracker()
        setContent {
            MaterialTheme(colorScheme = darkColorScheme(primary = Color.Cyan, surface = ground)) {
                Surface(Modifier.fillMaxSize(), color = ground, contentColor = Color.White) {
                    Screen()
                }
            }
        }
    }

    private fun prepareTracker() {
        if (ready || preparing?.isActive == true) return
        preparing = scope.launch {
            try {
                Follower.prepare(applicationContext)
                ready = true
                startFollowing()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Preparing tracker", e)
                tap = null
                message("The tracker could not start.")
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        receive(intent)
    }

    @Suppress("DEPRECATION")
    private fun receive(intent: Intent) {
        if (intent.action != Intent.ACTION_SEND) return
        val stream = if (Build.VERSION.SDK_INT >= 33) {
            intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
        } else intent.getParcelableExtra<Uri>(Intent.EXTRA_STREAM)
        val uri = stream ?: intent.clipData?.getItemAt(0)?.uri ?: intent.data
        if (uri?.scheme == "content") open(uri) else message(UNREADABLE)
    }

    override fun onResume() {
        super.onResume()
        foreground = true
        resumeVideo()
    }

    private fun resumeVideo() {
        if (foreground && !about && !finishingClip && (preview?.requested != null || result != null)) {
            player?.play()
        }
    }

    override fun onPause() {
        foreground = false
        player?.pause()
        super.onPause()
    }

    override fun onDestroy() {
        scope.cancel()
        release()
        super.onDestroy()
    }

    private fun release() {
        display.removeCallbacksAndMessages(null)
        saving?.cancel()
        saving = null
        writing = false
        preview?.requested = null
        preview = null
        val old = player
        player = null
        old?.release()
    }

    private fun message(text: String) = Toast.makeText(this, text, Toast.LENGTH_LONG).show()

    private fun open(uri: Uri) {
        release()
        source = uri
        generation++
        result = null
        saved = null
        tap = null
        firstFrame = false
        followed = false
        finishingClip = false
        canSave = false
        wide = 0
        frames.clear()
        about = false
    }

    private fun reject(text: String) {
        message(text)
        if (source != cat || result != null) open(cat)
    }

    private fun newPlayer(): ExoPlayer {
        val next = ExoPlayer.Builder(this).setUsePlatformDiagnostics(false).build()
        next.addListener(object : Player.Listener {
            override fun onPlayerError(error: PlaybackException) {
                Log.e(TAG, "Playing video", error)
                if (next === player) reject(UNREADABLE)
            }

            override fun onTracksChanged(tracks: Tracks) {
                val formats = tracks.groups.filter { it.isSelected }.map { it.getTrackFormat(0) }
                val pq = formats.any { it.colorInfo?.colorTransfer == C.COLOR_TRANSFER_ST2084 }
                if (next === player) preview?.white = if (pq) 0.02f else 0.26f
            }

            override fun onPlaybackStateChanged(playbackState: Int) {
                if (next !== player || preview == null) return
                if (playbackState == Player.STATE_READY && next.videoFormat == null) reject(UNREADABLE)
                if (playbackState == Player.STATE_ENDED) {
                    if (frames.isEmpty()) reject(UNREADABLE) else finishClip(false)
                }
            }
        })
        player = next
        return next
    }

    private fun showSource(size: IntSize, gap: Int) {
        if (size.width == 0 || size.height == 0) return
        val drawn = preview
        if (drawn != null && foreground && tap == null && (drawn.width != size.width || drawn.height != size.height)) {
            return about.let { shown ->
                open(source)
                about = shown
            }
        }
        if (player != null) return
        val next = newPlayer()
        val effect = FollowEffect(size.width, size.height, gap, onSize = { width, height ->
            runOnUiThread {
                if (next === player) {
                    if (width <= height) reject("This video is already tall. Open a wide one.")
                    else {
                        wide = (size.width.toDouble() * height / width).roundToInt()
                        crop = height * 9.0 / (width * 16)
                    }
                }
            }
        }, onFrame = { frame -> runOnUiThread { accept(frame) } })
        preview = effect
        next.setVideoFrameMetadataListener { timeUs, releaseNs, _, _ ->
            val request = effect.requested
            val now = System.nanoTime()
            val waitMs = if (releaseNs > now) (releaseNs - now) / 1_000_000 else 0L
            display.postDelayed({
                if (preview === effect && request === effect.requested) {
                    effect.shownUs = timeUs
                    if (!firstFrame) {
                        firstFrame = true
                        startFollowing()
                    }
                    updateStatus(timeUs)
                }
            }, waitMs)
        }
        next.setVideoEffects(listOf(effect))
        next.setMediaItem(MediaItem.fromUri(source))
        next.prepare()
    }

    fun tapAt(x: Float, y: Float) {
        val effect = preview ?: return
        if (finishingClip || !firstFrame || x !in 0f..1f || y !in 0f..1f) return
        val point = Tap(x, y, effect.shownUs)
        player?.pause()
        effect.requested = null
        tap = point
        firstFoundUs = null
        canSave = false
        lost = false
        frames.clear()
        prepareTracker()
        startFollowing()
    }

    private fun startFollowing() {
        val next = player ?: return
        val effect = preview ?: return
        val point = tap ?: return
        if (!ready || !firstFrame || effect.requested === point || finishingClip) return
        initialDrops = next.videoDecoderCounters?.droppedBufferCount ?: 0
        val ms = point.timeUs / 1000
        // ExoPlayer can elide a seek to the current millisecond, including the paused first frame.
        if (next.currentPosition == ms) next.seekTo(ms + 1)
        effect.requested = point
        next.seekTo(ms)
        resumeVideo()
    }

    // Presentation can lag the GL thread by several frames.
    private fun updateStatus(shownUs: Long) {
        val point = tap ?: return
        val frame = frames.lastOrNull { it.timeUs <= shownUs } ?: return
        followed = true
        lost = !frame.found
        canSave = firstFoundUs?.let { frame.timeUs - it >= 500_000 } == true
        if (shownUs - point.timeUs >= LIMIT_US) finishClip(false)
    }

    private fun accept(frame: Frame) {
        if (frame.tap !== tap || finishingClip || result != null) return
        if (frame.timeUs <= (frames.lastOrNull()?.timeUs ?: -1L)) return
        frames.add(frame)
        if (frame.found && firstFoundUs == null) firstFoundUs = frame.timeUs
        frame.stats?.let {
            val drops = (player?.videoDecoderCounters?.droppedBufferCount ?: 0) - initialDrops
            Log.i(TAG, "$it, dropped ${drops.coerceAtLeast(0)}")
        }
    }

    private fun finishClip(autoSave: Boolean) {
        val current = player ?: return
        val point = tap ?: return
        if (finishingClip || frames.isEmpty()) return
        finishingClip = true
        current.pause()
        val shown = if (autoSave) preview?.shownUs ?: frames.last().timeUs else frames.last().timeUs
        val kept = frames.takeWhile { it.timeUs <= shown }.ifEmpty { frames.take(1) }
        val last = kept.last().timeUs
        val interval = frames.getOrNull(kept.size)?.let { it.timeUs - last }
            ?: kept.getOrNull(kept.size - 2)?.let { last - it.timeUs } ?: 41_667L
        val duration = current.duration.takeIf { it > 0 }?.times(1000) ?: Long.MAX_VALUE
        val end = minOf(last + interval, duration, point.timeUs + LIMIT_US).coerceAtLeast(last + 1)
        val audio = current.audioFormat != null
        val uri = source
        val fraction = crop
        val found = kept.count { it.found }
        val ms = SystemClock.elapsedRealtime() - point.atMs
        Log.i(TAG, "followed ${kept.size} frames in $ms ms, found $found")
        scope.launch {
            val video = withContext(Dispatchers.Default) {
                TallVideo(uri, point.timeUs, end, fraction, kept.mapNotNull { it.sample },
                    kept.size, found, audio)
            }
            if (current !== player) return@launch
            release()
            result = video
            finishingClip = false
            val loop = newPlayer()
            loop.setVideoEffects(video.effects())
            loop.setMediaItem(video.item)
            loop.repeatMode = Player.REPEAT_MODE_ONE
            loop.prepare()
            resumeVideo()
            if (autoSave) save()
        }
    }

    fun save() {
        val video = result ?: return
        if (writing || saved != null) return
        percent = 0
        writing = true
        saving = Save(applicationContext, video, progress = {
            runOnUiThread { if (video === result) percent = it }
        }, finished = { uri ->
            runOnUiThread {
                if (video === result && !isDestroyed) {
                    saving = null
                    writing = false
                    saved = uri
                    if (uri == null) message("The video could not be saved.")
                }
            }
        }).also { it.start() }
    }

    private fun share(uri: Uri) {
        val send = Intent(Intent.ACTION_SEND).apply {
            type = "video/mp4"
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(Intent.createChooser(send, "Share"))
    }

    @Composable
    private fun Screen() {
        val tall = result != null
        BackHandler(enabled = tall) { open(source) }
        Column(Modifier.fillMaxSize().safeDrawingPadding(), horizontalAlignment = Alignment.CenterHorizontally) {
            Panel(Modifier.fillMaxWidth().height(56.dp), contentAlignment = Alignment.Center) {
                Text(if (tall) "Tall video" else "Follow Crop", fontSize = 24.sp, fontWeight = FontWeight.Bold)
                if (!tall) {
                    IconButton(
                        onClick = {
                            player?.pause()
                            about = true
                        },
                        modifier = Modifier.align(Alignment.CenterStart).semantics { contentDescription = "About" }
                    ) {
                        Canvas(Modifier.size(24.dp)) {
                            drawCircle(Color.White, style = Stroke(1.5.dp.toPx()))
                        }
                        Text("i", color = Color.White, fontWeight = FontWeight.Bold)
                    }
                    TextButton(
                        onClick = { picker.launch(PickVisualMediaRequest(PickVisualMedia.VideoOnly)) },
                        modifier = Modifier.align(Alignment.CenterEnd)
                    ) { Text("Open", fontSize = 16.sp) }
                }
            }
            Panel(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                if (tall) {
                    PlayerSurface(player, Modifier.aspectRatio(9f / 16))
                    if (rememberPresentationState(player).coverSurface) Panel(Modifier.fillMaxSize().background(ground))
                } else key(generation) { PreviewSurface() }
            }
            Panel(Modifier.fillMaxWidth().height(64.dp), contentAlignment = Alignment.Center) {
                val uri = saved
                when {
                    !tall -> TextButton(onClick = { finishClip(true) }, enabled = canSave) {
                        Text(SAVE, fontSize = 17.sp)
                    }
                    uri != null -> Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("Saved to your phone")
                        TextButton(onClick = { share(uri) }) { Text("Share") }
                        TextButton(onClick = { open(source) }) { Text("Again") }
                    }
                    writing -> Text("Saving… $percent%", fontSize = 18.sp)
                    else -> TextButton(onClick = ::save) { Text(SAVE, fontSize = 17.sp) }
                }
            }
        }
        if (about) About()
    }

    @Composable
    private fun PreviewSurface() {
        val gap = 44.dp
        val density = LocalDensity.current
        val gapPx = with(density) { gap.roundToPx() }
        var area by remember { mutableStateOf(IntSize.Zero) }
        // Where the wide video is. The player fits its picture into the surface when the window has changed since.
        val high = wide
        val drawn = preview?.takeIf { high > 0 && area != IntSize.Zero }
        val scale = if (drawn == null) 1f else minOf(area.width.toFloat() / drawn.width, area.height.toFloat() / drawn.height)
        val video = if (drawn == null) Rect.Zero else Rect(
            Offset((area.width - drawn.width * scale) / 2, (area.height - drawn.height * scale) / 2),
            Size(drawn.width * scale, high * scale)
        )
        Panel(Modifier.fillMaxSize().onSizeChanged {
            area = it
            showSource(it, gapPx)
        }) {
            PlayerSurface(player, Modifier.fillMaxSize().pointerInput(video) {
                detectTapGestures { p ->
                    if (video.contains(p)) tapAt((p.x - video.left) / video.width, (p.y - video.top) / video.height)
                }
            })
            // The app's own ground around the two pictures, and an empty frame until something is followed.
            val point = tap
            Canvas(Modifier.fillMaxSize()) {
                if (drawn == null) return@Canvas drawRect(ground)
                val (left, top, across, down) = drawn.tall(high)
                val place = Rect(Offset(video.left + left * scale, video.top + top * scale), Size(across * scale, down * scale))
                clipRect(video.left, video.top, video.right, video.bottom, ClipOp.Difference) {
                    if (followed) clipRect(place.left, place.top, place.right, place.bottom, ClipOp.Difference) {
                        drawRect(ground)
                    } else {
                        drawRect(ground)
                        drawRect(Color(0xFF434A50), place.topLeft, place.size, style = Stroke(1.dp.toPx()))
                    }
                }
            }
            if (drawn != null) {
                // Drawn by the player. This gives the picture a name for screen readers.
                Spacer(Modifier.offset { IntOffset(video.left.roundToInt(), video.top.roundToInt()) }
                    .size(with(density) { video.size.toDpSize() })
                    .semantics { contentDescription = "Wide video" })
                Panel(Modifier.offset { IntOffset(0, video.bottom.roundToInt()) }.fillMaxWidth().height(gap * scale),
                    contentAlignment = Alignment.Center) {
                    Text(when {
                        tap == null -> "Tap what to keep in view"
                        !ready -> "Getting ready…"
                        lost -> "It is out of view"
                        else -> "Following it on this phone"
                    }, fontSize = 18.sp, maxLines = 1)
                }
            }
            if (point != null) {
                var ring by remember(point) { mutableStateOf(true) }
                LaunchedEffect(point) {
                    delay(700)
                    ring = false
                }
                if (ring) Canvas(Modifier.fillMaxSize()) {
                    drawCircle(Color.White, video.width / 19,
                        Offset(video.left + point.x * video.width, video.top + point.y * video.height),
                        style = Stroke(3.dp.toPx()))
                }
            }
        }
    }

    @OptIn(ExperimentalMaterial3Api::class)
    @Composable
    private fun About() {
        var notices by remember { mutableStateOf(false) }
        ModalBottomSheet(
            onDismissRequest = {
                about = false
                resumeVideo()
            },
            sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
        ) {
            if (notices) Notices() else {
                LazyColumn(
                    Modifier.fillMaxWidth().padding(horizontal = 24.dp),
                    verticalArrangement = Arrangement.spacedBy(16.dp)
                ) {
                    item { Text("Follow Crop", style = MaterialTheme.typography.headlineSmall) }
                    item { Text("Tap a subject in a wide video to keep it in view. Save the result as a tall video.") }
                    item { Text("Runs on MediaPipe Mask Tracker 1.5.0 (Google) and LiteRT. Model: EdgeTAM (Meta), which builds on SAM 2 and RepViT. All Apache License 2.0.") }
                    item { Text("Cat video: Dzkouslavia, Wikimedia Commons, CC0.") }
                    item { Text("Not made or endorsed by Google or Meta.") }
                    item { Text("This app has no internet permission. Your videos stay on the phone.") }
                    item { TextButton(onClick = { notices = true }) { Text("Open-source notices") } }
                }
            }
        }
    }

    @Composable
    private fun Notices() {
        val lines = remember { mutableStateListOf<String>() }
        val state = rememberLazyListState()
        LaunchedEffect(Unit) {
            try {
                withContext(Dispatchers.IO) {
                    assets.open("notices.txt").bufferedReader().use { reader ->
                        while (isActive) {
                            val batch = ArrayList<String>(200)
                            for (i in 0 until 200) batch.add(reader.readLine() ?: break)
                            if (batch.isEmpty()) break
                            withContext(Dispatchers.Main) {
                                lines.addAll(batch)
                                snapshotFlow { state.layoutInfo.visibleItemsInfo.lastOrNull()?.index ?: 0 }
                                    .first { it >= lines.size - 40 }
                            }
                        }
                    }
                }
            } catch (e: java.io.IOException) {
                Log.e(TAG, "Reading notices", e)
                message("The notices could not be read.")
            }
        }
        LazyColumn(Modifier.fillMaxWidth().padding(horizontal = 20.dp), state = state) {
            items(lines) { Text(it, style = MaterialTheme.typography.bodySmall) }
        }
    }
}
