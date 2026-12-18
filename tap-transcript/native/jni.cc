/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <jni.h>

#include <memory>
#include <string>
#include <vector>

#include "rehearsal/transcriber.h"

namespace {
// NativeEngine serializes access on the Kotlin side.
std::unique_ptr<rehearsal::Engine> engine;

void Fail(JNIEnv* env, const std::string& message) {
  env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), message.c_str());
}

std::string CopyPath(JNIEnv* env, jstring path) {
  const char* chars = env->GetStringUTFChars(path, nullptr);
  if (!chars) return {};
  std::string result(chars);
  env->ReleaseStringUTFChars(path, chars);
  return result;
}
}

extern "C" JNIEXPORT void JNICALL
Java_com_talkrehearsal_demo_NativeEngine_load(JNIEnv* env, jobject,
                                               jstring model, jstring cache) {
  const auto path = CopyPath(env, model);
  if (env->ExceptionCheck()) return;
  const auto dir = CopyPath(env, cache);
  if (env->ExceptionCheck()) return;
  auto result = rehearsal::Load(path, dir);
  if (!result.ok()) return Fail(env, result.status().ToString());
  engine = std::move(*result);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_talkrehearsal_demo_NativeEngine_transcribe(JNIEnv* env, jobject,
                                                     jfloatArray audio) {
  if (!engine) {
    Fail(env, "Load the engine first");
    return nullptr;
  }
  std::vector<float> pcm(env->GetArrayLength(audio));
  env->GetFloatArrayRegion(audio, 0, pcm.size(), pcm.data());
  if (env->ExceptionCheck()) return nullptr;
  auto text = rehearsal::Transcribe(*engine, pcm);
  if (!text.ok()) {
    Fail(env, text.status().ToString());
    return nullptr;
  }
  // Text is standard UTF-8. NewStringUTF expects modified UTF-8.
  auto bytes = env->NewByteArray(text->size());
  if (!bytes) return nullptr;
  env->SetByteArrayRegion(bytes, 0, text->size(),
                          reinterpret_cast<const jbyte*>(text->data()));
  auto cls = env->FindClass("java/lang/String");
  auto ctor = env->GetMethodID(cls, "<init>", "([BLjava/lang/String;)V");
  return static_cast<jstring>(env->NewObject(cls, ctor, bytes, env->NewStringUTF("UTF-8")));
}
