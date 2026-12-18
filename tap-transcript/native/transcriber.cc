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

#include "rehearsal/transcriber.h"

#include <algorithm>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status_macros.h"
#include "omni/base/io_types.h"
#include "runtime/proto/speech2text_session_config.pb.h"

namespace rehearsal {
using litert::omni::OmniSession;
using litert::omni::PushInputSource;
using litert::omni::TextOutput;
using litert::lm::proto::Speech2TextSessionConfig;

absl::StatusOr<std::unique_ptr<Engine>> Load(const std::string& model,
                                             const std::string& cache) {
  Engine::Settings settings;
  settings.backend = Engine::Settings::Backend::kCpu;
  settings.num_threads = 4;
  settings.cache_dir = cache;
  settings.model_path = model;
  Speech2TextSessionConfig config;
  config.set_overlap_ratio(0.4f);
  config.set_text_merger_type(Speech2TextSessionConfig::TEXT_MERGER_TYPE_TIMESTAMP);
  return Engine::Create("whisper", settings, &config);
}

absl::StatusOr<std::string> Transcribe(Engine& engine, std::span<const float> pcm) {
  constexpr size_t rate = 16000;
  if (pcm.empty() || pcm.size() > rate * 30) {
    return absl::InvalidArgumentError("Expected up to 30 seconds of mono 16 kHz audio");
  }
  auto input = std::make_unique<PushInputSource>();
  auto* source = input.get();
  ABSL_ASSIGN_OR_RETURN(auto session, engine.CreateSession(std::move(input)));
  ABSL_RETURN_IF_ERROR(source->PushInput(OmniSession::AudioInputMetadata{
      .sample_rate_hz = rate, .num_channels = 1}));
  for (size_t i = 0; i < pcm.size(); i += rate) {
    auto chunk = pcm.subspan(i, std::min(rate, pcm.size() - i));
    ABSL_RETURN_IF_ERROR(source->PushInput(OmniSession::AudioInput{
        .pcm_samples = std::vector<float>(chunk.begin(), chunk.end())}));
  }
  source->Finish();

  std::string text;
  const auto collect = [&](const OmniSession::Output& out) {
    const auto* part = std::get_if<TextOutput>(&out);
    if (part && !part->confirmed_text.empty()) {
      if (!text.empty()) text += " ";
      text += part->confirmed_text;
    }
  };
  for (;;) {
    auto next = session->ProcessNext();
    if (next.ok()) {
      collect(*next);
    } else if (absl::IsOutOfRange(next.status()) || absl::IsNotFound(next.status())) {
      ABSL_ASSIGN_OR_RETURN(auto last, session->Flush());
      collect(last);
      return text;
    } else {
      return next.status();
    }
  }
}
}  // namespace rehearsal
