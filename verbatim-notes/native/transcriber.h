#pragma once

#include <memory>
#include <span>
#include <string>

#include "absl/status/statusor.h"
#include "omni/omni_engine.h"

namespace rehearsal {
using Engine = litert::omni::OmniEngine;
absl::StatusOr<std::unique_ptr<Engine>> Load(const std::string& model,
                                             const std::string& cache);
absl::StatusOr<std::string> Transcribe(Engine& engine, std::span<const float> pcm);
}  // namespace rehearsal
