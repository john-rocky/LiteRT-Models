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
import androidx.compose.ui.res.stringResource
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

private val cat = Uri.parse(CAT)
private val ground = Color(0xFF0F1418)

@UnstableApi
class MainActivity : ComponentActivity() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val display = Handler(Looper.getMainLooper())
    var loaded by mutableStateOf(false)
        private set
    private val session get() = Saves.session
    private val source get() = Uri.parse(session.source)
    private var replayUntilUs by mutableLongStateOf(0L)
    private val stopping get() = Saves.stopping
    var confirmCancel by mutableStateOf(false)
        private set
    private var confirmSilent by mutableStateOf(false)
    private var generation by mutableIntStateOf(0)
    private var player by mutableStateOf<ExoPlayer?>(null)
    private var preview: FollowEffect? = null
    private var sourceSound = Sound.NONE
    private var wide by mutableIntStateOf(0)
    private var crop = 0.0
    private var foreground = false
    private var about by mutableStateOf(false)
    private var ready by mutableStateOf(false)
    private var preparing: Job? = null
    private var minute: Job? = null
    private var tap by mutableStateOf<Tap?>(null)
    private var lost by mutableStateOf(false)
    private var followed by mutableStateOf(false) // a followed picture is on the screen
    private var canSave by mutableStateOf(false)
    private var firstFoundUs: Long? = null
    private val frames = mutableListOf<Frame>()
    private var initialDrops = 0
    private var finishingClip = false
    private var playingOutput: Uri? = null

    var outputReady = false
        private set
    var firstFrame = false
        private set
    var result by mutableStateOf<TallVideo?>(null)
        private set
    val saved get() = session.saved?.let { Uri.parse(it) }
    private val writing get() = session.writing

    private var pendingPick: Uri? = null
    private val picker = registerForActivityResult(PickVisualMedia()) {
        if (!loaded) pendingPick = it else if (it != null && !session.blocked) open(it)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val bars = SystemBarStyle.dark(ground.toArgb())
        enableEdgeToEdge(bars, bars)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val history = intent.flags and Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY != 0
        val again = savedInstanceState != null || history
        receiveLaunch = !again
        Saves.attach(applicationContext, again, changed)
        setContent {
            MaterialTheme(colorScheme = darkColorScheme(primary = Color.Cyan, surface = ground)) {
                Surface(Modifier.fillMaxSize(), color = ground, contentColor = Color.White) {
                    if (loaded) Screen() else Panel(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                        CircularProgressIndicator()
                    }
                }
            }
        }
    }

    private var receiveLaunch = false
    private val changed: () -> Unit = {
        if (!loaded) {
            loaded = true
            val restored = session
            val selected = restored.picked(pendingPick?.toString())
            pendingPick = null
            if (selected !== restored) open(Uri.parse(selected.source))
            if (receiveLaunch) receive(intent)
            if (restored === session) restored.follow?.let {
                tap = Tap(it.x, it.y, it.tapUs, SystemClock.elapsedRealtime())
                replayUntilUs = it.positionUs
            }
            prepareTracker()
        }
        if (!writing) confirmCancel = false
        val video = Saves.video
        when {
            session.export?.stage == Stage.CANCELLED -> resetPreview()
            session.unknown -> {
                release()
                result = null
            }
            saved != null && playingOutput != saved -> showResult(null)
            video != null && result !== video -> showResult(video)
        }
        if (session.soundFailed) confirmSilent = true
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
                message(getString(R.string.tracker_failed))
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        if (loaded) receive(intent) else receiveLaunch = true
    }

    @Suppress("DEPRECATION")
    private fun receive(intent: Intent) {
        if (intent.action != Intent.ACTION_SEND) return
        if (session.blocked) return message(getString(R.string.saving_busy))
        val stream = if (Build.VERSION.SDK_INT >= 33) {
            intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
        } else intent.getParcelableExtra<Uri>(Intent.EXTRA_STREAM)
        val uri = stream ?: intent.clipData?.getItemAt(0)?.uri ?: intent.data
        if (uri?.scheme == "content") open(uri) else message(getString(R.string.unreadable))
    }

    override fun onResume() {
        super.onResume()
        foreground = true
        resumeVideo()
    }

    private fun resumeVideo() {
        if (foreground && !about && !finishingClip && (preview?.requested != null || result != null || saved != null)) {
            val current = player ?: return
            current.play()
            val point = preview?.requested ?: return
            minute?.cancel()
            minute = scope.launch {
                while (isActive) {
                    delay(100)
                    val position = current.currentPosition * 1000
                    val recorded = session.follow?.positionUs ?: point.timeUs
                    when (point.tick(preview?.requested, position, recorded)) {
                        Tick.STOP_POLLING -> break
                        Tick.LIMIT -> if (frames.isNotEmpty()) {
                            finishClip(Stop.LIMIT)
                            break
                        }
                        Tick.CHECKPOINT -> Saves.checkpoint(session.following(point.x, point.y, point.timeUs, position))
                        Tick.WAIT -> Unit
                    }
                    if (!canSave) preview?.let { updateStatus(it.shownUs, position) }
                }
            }
        }
    }

    private fun pauseVideo() {
        minute?.cancel()
        player?.pause()
    }

    override fun onPause() {
        foreground = false
        pauseVideo()
        if (session.clip == null) tap?.let {
            val position = maxOf(replayUntilUs, (player?.currentPosition ?: 0L) * 1000)
            Saves.checkpoint(session.following(it.x, it.y, it.timeUs, position))
        }
        super.onPause()
    }

    override fun onDestroy() {
        Saves.detach(changed)
        scope.cancel()
        release()
        super.onDestroy()
    }

    private fun release() {
        minute?.cancel()
        display.removeCallbacksAndMessages(null)
        playingOutput = null
        outputReady = false
        preview?.requested = null
        preview = null
        val old = player
        player = null
        old?.release()
    }

    private fun message(text: String) = Toast.makeText(this, text, Toast.LENGTH_LONG).show()

    fun open(uri: Uri) {
        if (session.blocked) return
        Saves.checkpoint(Session(uri.toString()))
        resetPreview()
    }

    private fun resetPreview() {
        result = null
        release()
        generation++
        confirmCancel = false
        confirmSilent = false
        replayUntilUs = 0L
        tap = null
        firstFrame = false
        followed = false
        finishingClip = false
        canSave = false
        wide = 0
        sourceSound = Sound.NONE
        frames.clear()
        about = false
    }

    private fun reject(text: String) {
        message(text)
        if (session.discardOnPlaybackError() && (source != cat || result != null)) open(cat)
    }

    private fun newPlayer(): ExoPlayer {
        val next = ExoPlayer.Builder(this).setUsePlatformDiagnostics(false).build()
        next.addListener(object : Player.Listener {
            override fun onPlayerError(error: PlaybackException) {
                Log.e(TAG, "Playing video", error)
                if (next === player) reject(getString(R.string.unreadable))
            }

            override fun onTracksChanged(tracks: Tracks) {
                if (next === player && preview != null) rememberSound(tracks)
                val formats = tracks.groups.filter { it.isSelected }.map { it.getTrackFormat(0) }
                val pq = formats.any { it.colorInfo?.colorTransfer == C.COLOR_TRANSFER_ST2084 }
                if (next === player) preview?.white = if (pq) 0.02f else 0.26f
            }

            override fun onPlaybackStateChanged(playbackState: Int) {
                if (next !== player) return
                if (preview == null) {
                    outputReady = playingOutput != null && playbackState == Player.STATE_READY
                    return
                }
                if (playbackState == Player.STATE_READY && next.videoFormat == null) reject(getString(R.string.unreadable))
                if (playbackState == Player.STATE_ENDED) {
                    if (frames.isEmpty()) reject(getString(R.string.unreadable)) else finishClip(Stop.END)
                }
            }
        })
        player = next
        return next
    }

    private fun rememberSound(tracks: Tracks) {
        val audio = tracks.groups.filter { it.type == C.TRACK_TYPE_AUDIO }
        sourceSound = soundtrack(audio.map { it.isSupported }, audio.any { it.isSelected }, sourceSound)
    }

    private fun showSource(size: IntSize, gap: Int) {
        if (session.clip != null || size.width == 0 || size.height == 0) return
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
                    if (width <= height) reject(getString(R.string.already_tall))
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
        val point = Tap(x, y, effect.shownUs, SystemClock.elapsedRealtime())
        pauseVideo()
        effect.requested = null
        tap = point
        Saves.checkpoint(session.following(x, y, point.timeUs, point.timeUs))
        replayUntilUs = 0L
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
    private fun updateStatus(shownUs: Long, positionUs: Long = shownUs) {
        val point = tap ?: return
        val frame = frames.lastOrNull { it.timeUs <= shownUs } ?: return
        followed = true
        lost = !frame.found
        if (positionUs >= replayUntilUs) replayUntilUs = 0L
        canSave = saveEnabled(replayUntilUs, positionUs, firstFoundUs)
        if (point.limitReached(shownUs)) finishClip(Stop.LIMIT)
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

    private fun finishClip(stop: Stop) {
        if (stop == Stop.SAVE && !canSave) return
        val current = player ?: return
        val point = tap ?: return
        if (finishingClip || frames.isEmpty()) return
        finishingClip = true
        pauseVideo()
        rememberSound(current.currentTracks)
        val clip = makeClip(stop, frames, preview?.shownUs ?: frames.last().timeUs,
            current.currentPosition * 1000, current.duration, crop, sourceSound)
        val ms = SystemClock.elapsedRealtime() - point.atMs
        Log.i(TAG, "followed ${clip.frames} frames in $ms ms, found ${clip.found}")
        val finished = Session(session.source, clip = clip)
        if (stop == Stop.SAVE) requestSave(finished) else Saves.checkpoint(finished)
    }

    private fun showResult(video: TallVideo?) {
        release()
        tap = null
        result = video
        finishingClip = false
        val loop = newPlayer()
        val output = saved
        playingOutput = output
        if (output != null) loop.setMediaItem(MediaItem.fromUri(output))
        else {
            val crop = checkNotNull(video)
            loop.setVideoEffects(crop.effects())
            loop.setMediaItem(crop.item)
        }
        loop.repeatMode = Player.REPEAT_MODE_ONE
        loop.prepare()
        resumeVideo()
    }

    fun save() {
        if (result == null || session.blocked || saved != null) return
        if (session.offerSilent) confirmSilent = true else requestSave(session)
    }

    private fun requestSave(finished: Session, allowSilent: Boolean = false) {
        if (session.blocked || saved != null) return
        val next = finished.requestSave(allowSilent)
        confirmSilent = next == null
        Saves.checkpoint(next ?: finished)
    }

    private fun share(uri: Uri) {
        val send = Intent(Intent.ACTION_SEND).apply {
            type = "video/mp4"
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(Intent.createChooser(send, getString(R.string.share)))
    }

    private fun back(confirmed: Boolean = false) {
        when (session.back(confirmed, stopping)) {
            Back.LEAVE -> open(source)
            Back.ASK -> confirmCancel = true
            Back.WAIT -> Unit
            Back.STOP -> {
                confirmCancel = false
                Saves.stop()
            }
        }
    }

    @Composable
    private fun Screen() {
        val tall = session.clip != null
        BackHandler(enabled = tall && !session.unknown) { back() }
        if (confirmCancel && writing) {
            AlertDialog(
                onDismissRequest = { confirmCancel = false },
                text = { Text(stringResource(R.string.stop_question)) },
                confirmButton = {
                    TextButton(onClick = { if (writing) back(confirmed = true) }) {
                        Text(stringResource(R.string.stop_save))
                    }
                },
                dismissButton = {
                    TextButton(onClick = { confirmCancel = false }) { Text(stringResource(R.string.keep_saving)) }
                }
            )
        }
        if (confirmSilent && result != null && session.offerSilent && !session.blocked) {
            AlertDialog(
                onDismissRequest = { confirmSilent = false },
                text = {
                    Text(stringResource(when {
                        session.clip?.sound == Sound.ASK -> R.string.sound_question
                        session.export?.failure?.problem == Problem.SOUND -> R.string.sound_failed
                        session.soundFailed -> R.string.with_sound_failed
                        else -> R.string.choose_sound
                    }))
                },
                confirmButton = {
                    TextButton(onClick = { requestSave(session, allowSilent = true) }) {
                        Text(stringResource(R.string.save_silent))
                    }
                },
                dismissButton = {
                    Column {
                        if (session.clip?.sound == Sound.KEEP) {
                            TextButton(onClick = { requestSave(session) }) { Text(stringResource(R.string.retry_sound)) }
                        }
                        TextButton(onClick = { confirmSilent = false }) { Text(stringResource(R.string.cancel)) }
                    }
                }
            )
        }
        Column(Modifier.fillMaxSize().safeDrawingPadding(), horizontalAlignment = Alignment.CenterHorizontally) {
            Panel(Modifier.fillMaxWidth().height(56.dp), contentAlignment = Alignment.Center) {
                Text(stringResource(if (tall) R.string.tall_video else R.string.app_title), fontSize = 24.sp, fontWeight = FontWeight.Bold)
                if (!tall) {
                    IconButton(
                        onClick = {
                            pauseVideo()
                            about = true
                        },
                        modifier = Modifier.align(Alignment.CenterStart).semantics { contentDescription = getString(R.string.about) }
                    ) {
                        Canvas(Modifier.size(24.dp)) {
                            drawCircle(Color.White, style = Stroke(1.5.dp.toPx()))
                        }
                        Text("i", color = Color.White, fontWeight = FontWeight.Bold)
                    }
                    TextButton(
                        onClick = { picker.launch(PickVisualMediaRequest(PickVisualMedia.VideoOnly)) },
                        modifier = Modifier.align(Alignment.CenterEnd)
                    ) { Text(stringResource(R.string.open), fontSize = 16.sp) }
                }
            }
            Panel(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                if (session.unknown) Text(stringResource(R.string.check_movies))
                else if (Saves.preparationFailed) {
                    TextButton(onClick = { Saves.checkpoint(session) }) { Text(stringResource(R.string.retry_preview)) }
                } else if (tall) {
                    // The surface is on the screen before its video is ready. Added together with the video, it can stay empty until the screen is touched.
                    val shown = player.takeIf { result != null || saved != null }
                    PlayerSurface(shown, Modifier.aspectRatio(9f / 16))
                    if (rememberPresentationState(shown).coverSurface) Panel(Modifier.fillMaxSize().background(ground), contentAlignment = Alignment.Center) {
                        if (shown == null) CircularProgressIndicator()
                    }
                } else key(generation) { PreviewSurface() }
            }
            Panel(Modifier.fillMaxWidth().height(64.dp), contentAlignment = Alignment.Center) {
                val uri = saved
                when {
                    !tall -> TextButton(onClick = { finishClip(Stop.SAVE) }, enabled = canSave) {
                        Text(stringResource(R.string.save), fontSize = 17.sp)
                    }
                    uri != null -> Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(stringResource(if (session.export?.omitSound == true)
                            R.string.saved_silent else R.string.saved))
                        TextButton(onClick = { share(uri) }) { Text(stringResource(R.string.share)) }
                        TextButton(onClick = { open(source) }) { Text(stringResource(R.string.again)) }
                    }
                    session.unknown -> Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(stringResource(R.string.unknown_save))
                        TextButton(onClick = Saves::recheck) { Text(stringResource(R.string.check_again)) }
                    }
                    stopping -> Text(stringResource(R.string.stopping))
                    Saves.preparing -> Text(stringResource(R.string.preparing))
                    writing -> Text(stringResource(R.string.saving, Saves.percent), fontSize = 18.sp)
                    session.export != null -> Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(stringResource(when {
                            session.export?.stage == Stage.INTERRUPTED -> R.string.interrupted
                            session.export?.failure?.problem == Problem.SOUND -> R.string.sound_error
                            else -> R.string.save_failed
                        }))
                        TextButton(onClick = ::save, enabled = result != null) { Text(stringResource(R.string.retry)) }
                    }
                    else -> TextButton(onClick = ::save, enabled = result != null) { Text(stringResource(R.string.save), fontSize = 17.sp) }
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
                    .semantics { contentDescription = getString(R.string.wide_video) })
                Panel(Modifier.offset { IntOffset(0, video.bottom.roundToInt()) }.fillMaxWidth().height(gap * scale),
                    contentAlignment = Alignment.Center) {
                    Text(when {
                        tap == null -> stringResource(R.string.tap_hint)
                        !ready -> stringResource(R.string.getting_ready)
                        replayUntilUs > 0L -> stringResource(R.string.replaying)
                        lost -> stringResource(R.string.lost)
                        else -> stringResource(R.string.following)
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
