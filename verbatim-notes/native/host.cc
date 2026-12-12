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
