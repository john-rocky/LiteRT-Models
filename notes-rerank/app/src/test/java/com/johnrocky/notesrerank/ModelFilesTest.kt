package com.johnrocky.notesrerank

import java.io.File
import java.net.InetAddress
import java.net.ServerSocket
import kotlin.concurrent.thread
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ModelFilesTest {
  @get:Rule val temp = TemporaryFolder()

  @Test
  fun checksumFailureCanBeRetriedWithoutReplacingTheInstalledFile() {
    ServerSocket(0, 2, InetAddress.getByName("127.0.0.1")).use { server ->
      val responses =
        thread(isDaemon = true) {
          for (body in listOf("bad", "abc")) server.accept().use { client ->
            val input = client.getInputStream().bufferedReader()
            while (!input.readLine().isNullOrEmpty()) {
              /* consume HTTP headers */
            }
            client
              .getOutputStream()
              .write(
                "HTTP/1.1 200 OK\r\nContent-Length: 3\r\nConnection: close\r\n\r\n$body"
                  .toByteArray()
              )
          }
        }
      val url = "http://127.0.0.1:${server.localPort}/fixture"
      val hash = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
      val manifest = "path\tbytes\tsha256\turl\nembed/fixture\t3\t$hash\t$url\n"
      val files = ModelFiles(temp.root, manifest.byteInputStream())
      val dest = File(temp.root, "embed/fixture")
      dest.parentFile!!.mkdirs()
      dest.writeText("old")
      assertThrows(IllegalArgumentException::class.java) { files.download {} }
      assertEquals("old", dest.readText())
      assertEquals(listOf("fixture"), dest.parentFile!!.list()!!.toList())
      val progress = mutableListOf<Int>()
      files.download { progress.add(it) }
      assertEquals(100, progress.last())
      assertEquals("abc", files.verify().getValue("embed/fixture").readText())
      responses.join()
      server.close()
      files.download {} // Verified local files work even after the server has closed.
    }
  }
}
