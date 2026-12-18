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

// Accept raw mono f32le on stdin so validation can exercise the phone's PCM conversion.
#include <fstream>
#include <iostream>
#include <vector>
#include "rehearsal/transcriber.h"

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  auto engine = rehearsal::Load(argv[1], argv[2]);
  if (!engine.ok()) { std::cerr << engine.status() << '\n'; return 1; }
  std::vector<float> pcm;
  float sample;
  while (std::cin.read(reinterpret_cast<char*>(&sample), sizeof(sample))) pcm.push_back(sample);
  if (!std::cin.eof() || std::cin.gcount() != 0) return 2;
  auto result = rehearsal::Transcribe(**engine, pcm);
  if (!result.ok()) { std::cerr << result.status() << '\n'; return 1; }
  std::ofstream out(argv[3], std::ios::binary);
  out << *result << '\n';
  out.close();
  return out ? 0 : 1;
}
