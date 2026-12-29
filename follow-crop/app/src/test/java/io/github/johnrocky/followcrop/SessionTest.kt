package io.github.johnrocky.followcrop

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SessionTest {
    private val source = "content://picker/videos/42"
    private val samples = listOf(
        Sample(200_000, Box(0.1, 0.3, 0.2, -0.02)), Sample(240_000, null),
        Sample(280_000, Box(0.4, 0.6, 0.5))
    )
    private val clip = Clip(200_000, 5_000_000, 0.31640625, samples, 120, 110, Sound.KEEP)
    private val ready = Session(source, clip = clip)
    private val active = checkNotNull(ready.requestSave())

    private fun roundTrip(session: Session): Session {
        val file = File.createTempFile("session", ".test")
        try {
            file.writeSession(session)
            return file.readSession()
        } finally {
            file.delete()
        }
    }

    @Test fun freshStartShowsTheCatUnlessASaveWasCutOff() {
        for (work in listOf(Session(source).following(0.5f, 0.5f, 0, 1_000_000), ready)) {
            assertEquals(work, work.opened(again = true))
            assertEquals(Session(), work.opened(again = false))
        }
        assertEquals(active, active.opened(again = false))
        val saved = active.terminal(checkNotNull(active.export).copy(stage = Stage.PUBLISHED, output = "content://movie"))
        assertEquals(Session(), saved.opened(again = false))
    }

    @Test fun stopBeforePublicationNeverUpdatesAndPersistsCancellation() {
        val gate = Publication(checkNotNull(active.export))
        assertEquals(Back.LEAVE, ready.back(false, false))
        assertEquals(Back.ASK, active.back(false, false))
        assertEquals(Back.STOP, active.back(true, false))
        assertTrue(gate.stop())
        assertEquals(Back.WAIT, active.back(true, true))
        gate.publish("content://movie") { error("Stop lost") }
        val stopped = roundTrip(active.terminal(checkNotNull(gate.finish())))
        assertEquals(Stage.CANCELLED, stopped.export?.stage)
        assertEquals(null, gate.finish())
    }

    @Test fun stopDuringOrAfterCommitCannotHideSuccess() {
        val gate = Publication(checkNotNull(active.export))
        gate.publish("content://movie") {
            assertTrue(!gate.stop())
            true
        }
        assertTrue(!gate.stop())
        val done = checkNotNull(gate.finish())
        assertEquals(Stage.PUBLISHED, done.stage)
        assertEquals("content://movie", done.output)
        assertEquals(null, gate.finish())
    }

    @Test fun ambiguousUpdateIsNeitherFailedNorCancelled() {
        for (throws in listOf(false, true)) {
            val gate = Publication(checkNotNull(active.export))
            val result = runCatching { gate.publish("content://movie") { if (throws) error("provider") else false } }
            assertEquals(throws, result.isFailure)
            assertTrue(!gate.stop())
            assertEquals(Stage.UNKNOWN, gate.finish()?.stage)
        }
    }

    @Test fun restoresSelectionTapAndPlaybackPosition() {
        val selected = Session(source)
        assertEquals(selected, roundTrip(selected))
        val following = selected.following(0.2f, 0.8f, 200_000, 3_500_000)
        assertEquals(Follow(0.2f, 0.8f, 200_000, 3_500_000), roundTrip(following).follow)
        assertEquals(200_000L, selected.following(0f, 0f, 200_000, 0).follow?.positionUs)
        assertEquals(60_200_000L, selected.following(0f, 0f, 200_000, 75_000_000).follow?.positionUs)
    }

    @Test fun oldNumericRequestStillFindsItsPublishedMovie() {
        val file = File.createTempFile("session", ".test")
        try {
            java.io.DataOutputStream(file.outputStream()).use {
                it.writeInt(1)
                it.writeUTF(source)
                it.writeBoolean(false)
                it.writeBoolean(true)
                it.writeLong(0)
                it.writeLong(1_000_000)
                it.writeDouble(0.3)
                it.writeInt(1)
                it.writeInt(0)
                it.writeUTF("KEEP")
                it.writeInt(0)
                it.writeLong(12345)
            }
            val legacy = file.readSession()
            val row = Movie("content://gallery/5", "app", MOVIES, "Follow Crop 12345.mp4", false)
            val check = legacy.lookup("app", { listOf(row) }, { error("delete") }, { throw it })
            assertEquals(row.uri, roundTrip(legacy.reconcile(check)).saved)
        } finally {
            file.delete()
        }
    }

    @Test fun uncertainQueriesPreserveIdentityAndBlockRetries() {
        for (throws in listOf(false, true)) {
            val check = active.lookup("app", { if (throws) error("query") else null }, {}, {})
            val unknown = roundTrip(active.reconcile(check))
            assertEquals(Stage.UNKNOWN, unknown.export?.stage)
            assertEquals(active.displayName, unknown.displayName)
            assertEquals(null, unknown.requestSave())
            assertEquals(unknown, unknown.picked("content://other"))
            assertEquals(unknown, unknown.accessible { error("source probe") })
            val state = SaveState(unknown)
            assertTrue(state === state.replace(Session()))
            assertTrue(state === state.rechecked(active, active.reconcile(Lookup.Absent)))
            val resolved = unknown.reconcile(Lookup.Found("content://movie"))
            val found = roundTrip(state.rechecked(unknown, resolved).session)
            assertEquals("content://movie", found.saved)
            assertEquals(null, found.requestSave())
            assertEquals(found, found.reconcile(Lookup.Absent))
        }
    }

    @Test fun publishedOutputReplacesPreviewEvenWithRevokedSource() {
        val done = roundTrip(active.reconcile(Lookup.Found("content://gallery/8")))
        assertEquals(null, done.previewSource)
        assertEquals("content://gallery/8", done.accessible { error("expired") }?.saved)
        assertTrue(!done.discardOnPlaybackError())
        assertEquals(source, ready.previewSource)
        assertEquals(null, ready.accessible { false })
        assertTrue(ready.discardOnPlaybackError())
    }

    @Test fun onlyExplicitRetryRebuildsInterruptedWorkWithANewId() {
        val interrupted = roundTrip(active).reconcile(Lookup.Absent)
        assertEquals(Stage.INTERRUPTED, interrupted.export?.stage)
        assertTrue(!interrupted.writing)
        val retry = checkNotNull(roundTrip(interrupted).requestSave())
        assertTrue(retry.writing && retry.displayName != active.displayName)
        assertEquals(null, retry.requestSave())
        assertEquals(active, active.picked("content://other"))
        assertEquals(Session("content://other"), ready.picked("content://other"))
        val failed = active.terminal(checkNotNull(active.export).copy(stage = Stage.FAILED))
        assertEquals(failed, roundTrip(failed).reconcile(Lookup.Absent))
        assertEquals(ready, roundTrip(ready).reconcile(Lookup.Unknown))
    }

    @Test fun reconstructedClipHasTheSamePathAndSound() {
        val restored = roundTrip(active).reconcile(Lookup.Absent)
        val rebuilt = checkNotNull(restored.requestSave()?.clip)
        assertEquals(Sound.KEEP, rebuilt.sound)
        val before = finalPath(samples, clip.crop, clip.fromUs, clip.toUs)
        val after = finalPath(rebuilt.samples, rebuilt.crop, rebuilt.fromUs, rebuilt.toUs)
        for (time in clip.fromUs until clip.toUs step 10_000) {
            assertEquals(before.leftAt(time), after.leftAt(time), 0.0)
        }
    }

    @Test fun requiresConsentBeforeDroppingSound() {
        val unsupported = ready.copy(clip = clip.copy(sound = Sound.ASK))
        assertEquals(null, unsupported.requestSave())
        val allowed = checkNotNull(unsupported.requestSave(allowSilent = true))
        assertEquals(allowed, roundTrip(allowed))
        assertEquals(null, allowed.reconcile(Lookup.Absent).requestSave())
        val silent = Session(clip = clip.copy(sound = Sound.NONE))
        assertTrue(checkNotNull(roundTrip(silent).requestSave()).writing)
    }

    @Test fun encoderErrorRetainsEvidenceAndSilentConsentIsPerAttempt() {
        val cause = IllegalStateException("audio/mp4a-latm encoder unavailable")
        val problem = active.transformFailure(Exception("codec", cause))
        assertEquals(Problem.SOUND, problem.problem)
        val gate = Publication(checkNotNull(active.export))
        val failed = roundTrip(active.terminal(checkNotNull(gate.finish(problem))))
        assertTrue(checkNotNull(failed.export?.failure).detail.contains("mp4a"))
        assertTrue(failed.offerSilent)
        assertTrue(!failed.discardOnPlaybackError())
        assertEquals(null, failed.saved)
        assertEquals(clip, failed.clip)
        assertTrue(checkNotNull(failed.requestSave()).withSound)
        val silent = roundTrip(checkNotNull(failed.requestSave(allowSilent = true)))
        assertTrue(!silent.withSound)
        assertEquals(clip, silent.clip)
        assertTrue(checkNotNull(silent.reconcile(Lookup.Absent).requestSave()).withSound)
        val saved = roundTrip(silent.reconcile(Lookup.Found("content://gallery/1")))
        assertTrue(saved.export?.omitSound == true)
        assertEquals(null, ready.requestSave(allowSilent = true))
        assertEquals(Problem.SAVE, silent.transformFailure(cause).problem)
        assertEquals(Problem.WITH_SOUND, active.transformFailure(Exception("codec")).problem)
        assertEquals(Problem.SAVE, active.transformFailure(Exception("ENOSPC")).problem)
    }

    @Test fun failedAudioInspectionNeverCallsPublish() {
        val video = listOf("video/avc", null)
        val both = video + "audio/mp4a-latm"
        var calls = 0
        val publish = { calls++; Unit }
        val unapproved = active.copy(clip = clip.copy(sound = Sound.ASK))
        assertEquals(Problem.SAVE, unapproved.publishChecked({ video }, { false }, publish)?.problem)
        assertEquals(Problem.SAVE, ready.publishChecked({ both }, { true }, publish)?.problem)
        val missing = checkNotNull(active.publishChecked({ video }, { true }, publish))
        assertEquals(Problem.SOUND, missing.problem)
        assertEquals(Problem.SOUND, active.publishChecked({ both }, { false }, publish)?.problem)
        assertEquals(Problem.WITH_SOUND, active.publishChecked({ error("read") }, { true }, publish)?.problem)
        assertEquals(0, calls)
        val failed = active.terminal(checkNotNull(active.export).copy(stage = Stage.FAILED, failure = missing))
        val silent = checkNotNull(failed.requestSave(true))
        assertEquals(null, silent.publishChecked({ video }, { false }, publish))
        assertEquals(null, active.publishChecked({ both }, { true }, publish))
        assertEquals(2, calls)
    }

    @Test fun recreationCannotStartAnotherSweepOrLoseTheNewListener() {
        val screens = Screens()
        var calls = 0
        var starts = 0
        val old = { error("obsolete listener") }
        val fresh = { calls++; Unit }
        screens.attach(old) { starts++ }
        screens.attach(fresh) { starts++ }
        screens.detach(old)
        screens.refresh()
        screens.detach(fresh)
        screens.refresh()
        screens.attach(fresh) { starts++ }
        assertEquals(1, starts)
        assertEquals(2, calls)
    }

    @Test fun duplicateStartsAndStaleCallbacksCannotReplaceTheCurrentExport() {
        val pending = SaveState().replace(active)
        assertTrue(pending === pending.replace(Session()))
        val running = pending.prepared(active, recorded = true, built = true)
        var encodes = 0
        running.launch({ error("cancelled") }, { encodes++ })
        assertEquals(1, encodes)
        val id = checkNotNull(active.export).id
        assertTrue(running.owns(id))
        assertTrue(running === running.prepared(active, true, true))
        val failed = active.terminal(checkNotNull(active.export).copy(stage = Stage.FAILED))
        val ended = running.finished(failed, true)
        assertTrue(!ended.owns(id))
        val next = checkNotNull(failed.requestSave())
        val retry = ended.replace(next).prepared(next, true, true)
        assertTrue(!retry.owns(id))
        assertTrue(retry === retry.finished(failed, true))
        assertTrue(retry === retry.prepared(active, true, true))
        assertTrue(retry.owns(next.export?.id))
    }

    @Test fun noEncodeBeforeCommitOrAfterEarlyStop() {
        val pending = SaveState().replace(active)
        val failed = pending.prepared(active, recorded = false, built = true)
        assertTrue(!failed.started && !failed.session.writing && !failed.stopping)
        assertTrue(!pending.prepared(active, true, false).started)
        val stopping = pending.stop().prepared(active, true, true)
        assertTrue(stopping.stopping)
        var cancelledBeforeStart = false
        failed.launch({ error("cancel") }, { error("unrecorded") })
        stopping.launch({ cancelledBeforeStart = true }, { error("late start") })
        assertTrue(cancelledBeforeStart)
        val cancelled = active.terminal(checkNotNull(active.export).copy(stage = Stage.CANCELLED))
        val unrecorded = stopping.finished(cancelled, false)
        assertEquals(clip, unrecorded.session.clip)
        assertEquals(Stage.FAILED, unrecorded.session.export?.stage)
        val stopped = stopping.finished(cancelled, true)
        assertEquals(null, stopped.session.clip)
        assertTrue(!stopped.stopping && !stopped.session.writing)
        val committed = active.reconcile(Lookup.Found("content://video"))
        assertEquals(committed, stopping.finished(committed, false).session)
    }

    @Test fun failedReplacementKeepsTheFileAndItsGrant() {
        val file = File.createTempFile("session", ".test")
        val temp = File(file.parentFile, file.name + ".tmp")
        val events = mutableListOf<String>()
        val checkpoints = Checkpoints(file,
            acquire = { events += "take" },
            grants = { listOf("broken", source) },
            release = {
                events += "release $it"
                assertEquals("content://new", file.readSession().source)
                if (it == "broken") error("release")
            },
            warn = { events += "warning" }
        )
        try {
            file.writeSession(ready)
            temp.writeBytes(byteArrayOf(1))
            assertEquals(ready, checkpoints.read())
            assertTrue(!temp.exists())
            // DataOutputStream.writeUTF cannot encode this length.
            assertTrue(!checkpoints.write(Session("content://" + "x".repeat(70_000))))
            assertTrue(!temp.exists())
            assertEquals(ready, file.readSession())
            assertEquals(listOf("take", "warning"), events)
            events.clear()
            assertTrue(checkpoints.write(Session("content://new")))
            assertEquals(listOf("take", "release broken", "warning", "release $source"), events)
        } finally {
            temp.delete()
            file.delete()
        }
    }

    @Test fun recordsWorkOnAVideoThatIsReadableOnlyForNow() {
        val file = File.createTempFile("session", ".test")
        try {
            val checkpoints = Checkpoints(file, { error("temporary") }, { emptyList() }, {}, {})
            assertTrue(checkpoints.write(ready))
            assertEquals(ready, checkpoints.read())
        } finally {
            file.delete()
        }
    }

    @Test fun refusesUnorderedAndOutOfRangeSamples() {
        for (times in listOf(listOf(199_999L), listOf(5_000_000L), listOf(210_000L, 200_000L),
            listOf(200_000L, 200_000L))) {
            val bad = clip.copy(samples = times.map { Sample(it, null) })
            assertTrue(runCatching { roundTrip(ready.copy(clip = bad)) }.isFailure)
        }
    }

    @Test fun rejectsIncompleteAndUnknownCheckpoints() {
        val file = File.createTempFile("session", ".test")
        try {
            file.writeSession(active)
            file.writeBytes(file.readBytes().dropLast(1).toByteArray())
            assertTrue(runCatching { file.readSession() }.isFailure)
            file.writeBytes(byteArrayOf(0, 0, 0, 99))
            assertTrue(runCatching { file.readSession() }.isFailure)
        } finally {
            file.delete()
        }
    }

    @Test fun removesOnlyExportTemps() {
        val dir = java.nio.file.Files.createTempDirectory("crop").toFile()
        try {
            val others = listOf("other-1234.mp4", "follow-mine.mp4", "follow-1234.mp4.bak", "cat.mp4")
            for (name in others + listOf("follow-1234.mp4", "follow--9.mp4")) {
                File(dir, name).writeBytes(byteArrayOf(1))
            }
            assertTrue(File(dir, "follow-7.mp4").mkdir())
            cleanCache(dir) { throw it }
            assertEquals((others + "follow-7.mp4").sorted(), dir.list()?.sorted())
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test fun insertionMustReachDiskBeforeCopyAndAmbiguousCommitCanBeFound() {
        val file = File.createTempFile("session", ".test")
        val uri = "content://movie/12"
        val gate = Publication(checkNotNull(active.export))
        var visible = false
        var cleaned = false
        try {
            file.writeSession(active)
            val attempt = runCatching {
                active.publishPending(gate, uri, { file.writeSession(it); true }, {
                    assertEquals(uri, file.readSession().export?.output)
                }, {
                    visible = true
                    error("lost reply")
                }, { cleaned = !visible })
            }
            assertTrue(attempt.isFailure && visible && !cleaned)
            val crashed = file.readSession()
            val unknown = active.terminal(checkNotNull(gate.finish()))
            val rows = listOf(Movie(uri, "app", MOVIES, "renamed.mp4", !visible))
            for (record in listOf(crashed, roundTrip(unknown))) {
                val lookup = record.lookup("app", { rows }, { error("public") }, { throw it })
                assertEquals(uri, record.reconcile(lookup).saved)
            }
        } finally {
            file.delete()
        }
    }

    @Test fun failedRowCheckpointAndMidCopyStopBothCleanWithoutPublishing() {
        for (ok in listOf(false, true)) {
            val gate = Publication(checkNotNull(active.export))
            var copied = false
            var removed = false
            var published = false
            val result = runCatching {
                active.publishPending(gate, "content://movie/12", { ok },
                    { copied = true; gate.stop() }, { published = true; true }, { removed = true })
            }
            assertEquals(ok, result.isSuccess)
            assertEquals(ok, copied)
            assertTrue(removed && !published)
            assertEquals(if (ok) Stage.CANCELLED else Stage.FAILED, gate.finish()?.stage)
        }
    }

    @Test fun failedDeleteDoesNotHideRenamedPublicationOrWidenCleanup() {
        val name = checkNotNull(active.displayName)
        val pending = Movie("content://row/1", "app", "$MOVIES/", name, true)
        val rows = listOf(pending,
            pending.copy(uri = "content://row/2", name = ".pending-456-Follow Crop 12.mp4"),
            pending.copy(owner = "other"), pending.copy(owner = null), pending.copy(path = "Movies/Other"),
            pending.copy(name = "My movie.mp4"), pending.copy(name = "Follow Crop 12.mp4", pending = false),
            pending.copy(uri = "content://row/7", name = "renamed.mp4", pending = false))
        val inserted = roundTrip(active.copy(export = checkNotNull(active.export).copy(output = "content://primary/7")))
        val removed = mutableListOf<String>()
        val lookup = inserted.lookup("app", { rows }, {
            removed += it
            if (removed.size == 1) error("delete")
        }, {})
        assertEquals(listOf("content://row/1", "content://row/2"), removed)
        assertEquals("content://primary/7", inserted.reconcile(lookup).saved)
        val published = pending.copy(pending = false)
        assertEquals(Lookup.Found(pending.uri), active.lookup("app", { listOf(published) }, {}, {}))
        assertEquals(Lookup.Unknown, active.lookup("app", { listOf(published.copy(owner = null)) }, {}, {}))
    }
}
