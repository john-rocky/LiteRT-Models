// Adapted from litert-community/fluid-speech-pro's ultra_asr_runner_p.cc.
// The fixed graph bindings and greedy TDT loop follow the reference runner.
#include <jni.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/litert_tensor_buffer_types.h"

#define LRT_CHECK(expr)                                    \
  do {                                                     \
    LiteRtStatus st = (expr);                              \
    if (st != kLiteRtStatusOk)                             \
      throw std::runtime_error(std::string(#expr) + ": " + \
                               LiteRtGetStatusString(st)); \
  } while (0)
namespace {
constexpr int kBlank = 8192;
constexpr int kDurations = 5;
using Clock = std::chrono::steady_clock;
constexpr int kVocab = 8193;  // token logits (blank = 8192 included)
constexpr int kT30 = 375;  // encoder frames of a 30 s window: the dump's frame
                           // = window * kT30 + frame

void DeleteCStringPayload(void* p) { delete[] static_cast<char*>(p); }
double Ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}
void AddToml(LiteRtOptions options, const char* identifier,
             const std::string& toml) {
  char* payload = new char[toml.size() + 1];
  std::memcpy(payload, toml.data(), toml.size());
  payload[toml.size()] = '\0';
  LiteRtOpaqueOptions opaque = nullptr;
  LRT_CHECK(LiteRtCreateOpaqueOptions(identifier, payload, DeleteCStringPayload,
                                      &opaque));
  LRT_CHECK(LiteRtAddOpaqueOptions(options, opaque));
}
struct Sig {  // one signature of a compiled model: its tensors in signature
              // order and their managed buffers
  LiteRtParamIndex index = 0;
  std::string key;
  std::vector<std::string> in_names, out_names;
  std::vector<LiteRtRankedTensorType> in_types, out_types;
  std::vector<size_t> in_elems, out_elems;
  std::vector<LiteRtTensorBuffer> ins, outs;
  int In(const std::vector<std::string>& names) const {
    for (auto& n : names)
      for (size_t i = 0; i < in_names.size(); ++i)
        if (in_names[i] == n) return (int)i;
    return -1;
  }
  int Out(const std::vector<std::string>& names) const {
    for (auto& n : names)
      for (size_t i = 0; i < out_names.size(); ++i)
        if (out_names[i] == n) return (int)i;
    return -1;
  }
};
struct M {
  std::string path, role;
  LiteRtModel model = nullptr;
  LiteRtOptions opts = nullptr;
  LiteRtCompiledModel cm = nullptr;
  std::vector<Sig> sigs;
  double compile_ms = 0;
  bool fully = false, non_cpu_fully = false;
  Sig& S(const std::string& key) {
    for (auto& s : sigs)
      if (s.key == key) return s;
    if (key.empty() && sigs.size() == 1) return sigs[0];
    std::printf("FATAL %s: no signature '%s' (has", role.c_str(), key.c_str());
    for (auto& s : sigs) std::printf(" %s", s.key.c_str());
    std::printf(")\n");
    std::fflush(stdout);
    throw std::runtime_error("Model signature does not match the card");
  }
};
// the tensor index by the contract's name (several spellings accepted); else
// the only tensor with that element count
int Pick(const Sig& s, bool input, const std::vector<std::string>& names,
         size_t elems, const char* what) {
  int i = input ? s.In(names) : s.Out(names);
  if (i < 0) {
    const auto& e = input ? s.in_elems : s.out_elems;
    int hit = -1, n = 0;
    for (size_t k = 0; k < e.size(); ++k)
      if (e[k] == elems) {
        hit = (int)k;
        ++n;
      }
    if (n == 1) i = hit;
  }
  if (i < 0 || (input ? s.in_elems[i] : s.out_elems[i]) != elems) {
    std::printf(
        "FATAL signature %s: %s %s (%zu elements) not found by name or a "
        "unique element count; tensors:",
        s.key.c_str(), input ? "input" : "output", what, elems);
    const auto& nm = input ? s.in_names : s.out_names;
    const auto& e = input ? s.in_elems : s.out_elems;
    for (size_t k = 0; k < nm.size(); ++k)
      std::printf(" %s(%zu)", nm[k].c_str(), e[k]);
    std::printf("\n");
    std::fflush(stdout);
    throw std::runtime_error("Model signature does not match the card");
  }
  return i;
}
void Write(LiteRtTensorBuffer b, const void* src, size_t bytes) {
  void* h = nullptr;
  LRT_CHECK(LiteRtLockTensorBuffer(b, &h, kLiteRtTensorBufferLockModeWrite));
  std::memcpy(h, src, bytes);
  LRT_CHECK(LiteRtUnlockTensorBuffer(b));
}
void Read(LiteRtTensorBuffer b, void* dst, size_t bytes) {
  void* h = nullptr;
  LRT_CHECK(LiteRtLockTensorBuffer(b, &h, kLiteRtTensorBufferLockModeRead));
  std::memcpy(dst, h, bytes);
  LRT_CHECK(LiteRtUnlockTensorBuffer(b));
}
double Run(M& m, Sig& s) {
  auto t = Clock::now();
  LRT_CHECK(LiteRtRunCompiledModel(m.cm, s.index, s.ins.size(), s.ins.data(),
                                   s.outs.size(), s.outs.data()));
  return Ms(t, Clock::now());
}
template <class T>
std::string JsonArr(const std::vector<T>& v) {
  std::string o = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) o += ",";
    o += std::to_string(v[i]);
  }
  return o + "]";
}

struct Runtime {
  LiteRtEnvironment env = nullptr;
  std::vector<M> models;
  ~Runtime() {
    for (auto& m : models) {
      for (auto& s : m.sigs) {
        for (auto b : s.outs)
          if (b) LiteRtDestroyTensorBuffer(b);
        for (auto b : s.ins)
          if (b) LiteRtDestroyTensorBuffer(b);
      }
      if (m.cm) LiteRtDestroyCompiledModel(m.cm);
      if (m.opts) LiteRtDestroyOptions(m.opts);
      if (m.model) LiteRtDestroyModel(m.model);
    }
    if (env) LiteRtDestroyEnvironment(env);
  }
};

std::string Utf8(JNIEnv* j, jstring value) {
  const char* bytes = j->GetStringUTFChars(value, nullptr);
  if (!bytes) throw std::runtime_error("Cannot read JNI string");
  std::string result(bytes);
  j->ReleaseStringUTFChars(value, bytes);
  return result;
}

void Transcribe(JNIEnv* j, jobject stream, const std::string& dir,
                const std::string& libdir, const std::string& accel) {
  const bool aot = accel == "npu";
  const int threads = 8, mel_threads = 2, dec_threads = 1;
  const int prec = kLiteRtDelegatePrecisionFp16, max_symbols = 10, eos = -1;
  const long win = 479840;
  Runtime runtime;
  auto& ms = runtime.models;
  auto& env = runtime.env;
  const LiteRtHwAcceleratorSet hw_enc =
      aot              ? (kLiteRtHwAcceleratorNpu | kLiteRtHwAcceleratorCpu)
      : accel == "gpu" ? kLiteRtHwAcceleratorGpu
                       : kLiteRtHwAcceleratorCpu;
  std::string prefix = dir + "/fluid_speech_pro_";
  std::string precision = accel == "gpu" ? "f16" : "i8";
  auto model = [&](std::string suffix, std::string role) {
    ms.emplace_back();
    ms.back().path = prefix + suffix + ".tflite";
    ms.back().role = role;
    return int(ms.size() - 1);
  };
  model(
      aot ? "encoder_7buckets_f16_sm8850_npu_aot" : "encoder_30s_" + precision,
      "enc");
  model("mel_30s", "mel");
  model("decoder_i8", "dec");
  struct Binding {
    int encoder, mel;
    std::string signature;
  };
  std::vector<Binding> bindings{{0, 1, aot ? "enc30" : ""}};
  for (const std::string label : {"5", "7.5", "10", "15", "20", "25"}) {
    if (!aot && label != "10" && label != "20") continue;
    int enc =
        aot ? 0 : model("encoder_" + label + "s_" + precision, "enc" + label);
    bindings.push_back({enc, model("mel_" + label + "s", "mel" + label),
                        aot ? "enc" + label : ""});
  }
  std::vector<LiteRtEnvOption> env_opts;
  auto add_env = [&](LiteRtEnvOptionTag tag, const std::string& v) {
    LiteRtEnvOption o{};
    o.tag = tag;
    o.value.type = kLiteRtAnyTypeString;
    o.value.str_value = v.c_str();
    env_opts.push_back(o);
  };
  add_env(kLiteRtEnvOptionTagRuntimeLibraryDir, libdir);
  add_env(kLiteRtEnvOptionTagDispatchLibraryDir, libdir);
  add_env(kLiteRtEnvOptionTagCompilerPluginLibraryDir, libdir);
  LRT_CHECK(
      LiteRtCreateEnvironment((int)env_opts.size(), env_opts.data(), &env));
  for (size_t k = 0; k < ms.size();
       ++k) {  // model[0] (the accelerated one) first
    M& m = ms[k];
    const bool is_enc = k == 0 || m.role.rfind("enc", 0) == 0;
    const LiteRtHwAcceleratorSet hw = is_enc ? hw_enc : kLiteRtHwAcceleratorCpu;
    LRT_CHECK(LiteRtCreateModelFromFile(env, m.path.c_str(), &m.model));
    LiteRtParamIndex n_sig = 0;
    LRT_CHECK(LiteRtGetNumModelSignatures(m.model, &n_sig));
    for (LiteRtParamIndex si = 0; si < n_sig; ++si) {
      Sig s;
      s.index = si;
      LiteRtSignature sig = nullptr;
      LRT_CHECK(LiteRtGetModelSignature(m.model, si, &sig));
      const char* key = nullptr;
      LRT_CHECK(LiteRtGetSignatureKey(sig, &key));
      s.key = key ? key : "";
      LiteRtParamIndex n_in = 0, n_out = 0;
      LRT_CHECK(LiteRtGetNumSignatureInputs(sig, &n_in));
      LRT_CHECK(LiteRtGetNumSignatureOutputs(sig, &n_out));
      s.in_types.resize(n_in);
      s.out_types.resize(n_out);
      s.in_elems.assign(n_in, 0);
      s.out_elems.assign(n_out, 0);
      for (LiteRtParamIndex i = 0; i < n_in; ++i) {
        LiteRtTensor t = nullptr;
        LRT_CHECK(LiteRtGetSignatureInputTensorByIndex(sig, i, &t));
        LRT_CHECK(LiteRtGetRankedTensorType(t, &s.in_types[i]));
        LRT_CHECK(
            LiteRtGetNumLayoutElements(&s.in_types[i].layout, &s.in_elems[i]));
        const char* nm = nullptr;
        LRT_CHECK(LiteRtGetSignatureInputName(sig, i, &nm));
        s.in_names.push_back(nm ? nm : "");
      }
      for (LiteRtParamIndex o = 0; o < n_out; ++o) {
        LiteRtTensor t = nullptr;
        LRT_CHECK(LiteRtGetSignatureOutputTensorByIndex(sig, o, &t));
        LRT_CHECK(LiteRtGetRankedTensorType(t, &s.out_types[o]));
        LRT_CHECK(LiteRtGetNumLayoutElements(&s.out_types[o].layout,
                                             &s.out_elems[o]));
        const char* nm = nullptr;
        LRT_CHECK(LiteRtGetSignatureOutputName(sig, o, &nm));
        s.out_names.push_back(nm ? nm : "");
      }
      m.sigs.push_back(s);
    }
    LRT_CHECK(LiteRtCreateOptions(&m.opts));
    LRT_CHECK(LiteRtSetOptionsHardwareAccelerators(m.opts, hw));
    AddToml(m.opts, "runtime_options_string",
            "enable_profiling = false\nerror_reporter_mode = 1\n");
    const int nt = is_enc                        ? threads
                   : m.role.rfind("mel", 0) == 0 ? mel_threads
                                                 : dec_threads;
    if (hw & kLiteRtHwAcceleratorCpu)
      AddToml(m.opts, "xnnpack", "num_threads = " + std::to_string(nt) + "\n");
    if (hw & kLiteRtHwAcceleratorGpu)
      AddToml(m.opts, "gpu_options",
              "precision = " + std::to_string(prec) + "\n");
    if ((hw & kLiteRtHwAcceleratorNpu))
      AddToml(m.opts, "qualcomm",
              "htp_performance_mode = 2\nqnn_lib_dir = \"" + libdir +
                  "\"\ndsp_skel_dir = \"" + libdir +
                  "\"\n");  // kLiteRtQualcommHtpPerformanceModeBurst

    LRT_CHECK(LiteRtCreateCompiledModel(env, m.model, m.opts, &m.cm));
    if (is_enc && accel != "cpu") {
      LRT_CHECK(
          LiteRtCompiledModelIsNonCpuFullyAccelerated(m.cm, &m.non_cpu_fully));
      if (!m.non_cpu_fully)
        throw std::runtime_error("Encoder was not fully accelerated on " +
                                 accel);
    }
    for (auto& s : m.sigs) {
      s.ins.assign(s.in_types.size(), nullptr);
      s.outs.assign(s.out_types.size(), nullptr);
      for (size_t i = 0; i < s.ins.size(); ++i) {
        LiteRtTensorBufferRequirements r = nullptr;
        LRT_CHECK(LiteRtGetCompiledModelInputBufferRequirements(m.cm, s.index,
                                                                i, &r));
        LRT_CHECK(LiteRtCreateManagedTensorBufferFromRequirements(
            env, &s.in_types[i], r, &s.ins[i]));
      }
      for (size_t o = 0; o < s.outs.size(); ++o) {
        LiteRtTensorBufferRequirements r = nullptr;
        LRT_CHECK(LiteRtGetCompiledModelOutputBufferRequirements(m.cm, s.index,
                                                                 o, &r));
        LRT_CHECK(LiteRtCreateManagedTensorBufferFromRequirements(
            env, &s.out_types[o], r, &s.outs[o]));
      }
    }
  }
  M& dec = ms[2];
  Sig& sp = dec.S("predict");
  Sig& sj = dec.S("joint");
  const int pi_tok = Pick(sp, true, {"token", "args_0"}, 1, "token");
  const int pi_h = Pick(sp, true, {"h", "args_1"}, 1280, "h");
  const int pi_c = Pick(sp, true, {"c", "args_2"}, 1280, "c");
  const int po_dec = Pick(sp, false, {"dec_out", "output_0"}, 640, "dec_out");
  const int po_h =
      Pick(sp, false, {"h_out", "h1", "new_h", "output_1"}, 1280, "h'");
  const int po_c =
      Pick(sp, false, {"c_out", "c1", "new_c", "output_2"}, 1280, "c'");
  const int ji_enc = Pick(sj, true, {"enc_frame", "args_0"}, 640, "enc_frame");
  const int ji_dec = Pick(sj, true, {"dec_out", "args_1"}, 640, "dec_out");
  const int jo_log =
      Pick(sj, false, {"logits", "output_0"}, kVocab + kDurations, "logits");
  if (pi_h == pi_c || po_h == po_c || ji_enc == ji_dec) {
    std::printf("FATAL ambiguous tensor binding (names not in the contract)\n");
    throw std::runtime_error("Invalid decoder or bucket binding");
  }
  if (sp.in_types[pi_tok].element_type != kLiteRtElementTypeInt32) {
    std::printf("FATAL the token input must be int32\n");
    throw std::runtime_error("Invalid decoder or bucket binding");
  }
  // one bucket = an encoder and its mel graph: [0] = the 30 s pair (model[0] /
  // model[1]), then the 10 s / 20 s pairs
  struct Bucket {
    int enc_k = 0, mel_k = 1, secs = 30;
    M* enc = nullptr;
    M* mel = nullptr;
    Sig* se = nullptr;
    Sig* sm = nullptr;
    int mi_audio = -1, mi_valid = -1, mo_feat = -1, mo_melmask = -1,
        mo_framemask = -1, ei_feat = -1, ei_melmask = -1, eo_enc = -1;
    size_t A = 0, T = 0, Tm = 0;
    std::vector<float> audio_win, feat, melmask, framemask, encv;
  };
  std::vector<Bucket> bk;
  auto add_bucket = [&](int ek, int mk, const std::string& signature) -> bool {
    Bucket b;
    b.enc_k = ek;
    b.mel_k = mk;
    b.enc = &ms[ek];
    b.mel = &ms[mk];
    b.se = &b.enc->S(signature);
    b.sm = &b.mel->S("");
    Sig& sm = *b.sm;
    Sig& se = *b.se;
    // mel<b>: audio [1, 160 x Tm] f32 + valid samples [1] i32 -> features
    // [1,128,Tm] + mel_mask [1,Tm] + frame_mask [1,T]
    b.mi_audio = sm.In({"audio", "args_0"});  // else the largest float32 input
    if (b.mi_audio < 0)
      for (size_t i = 0; i < sm.in_elems.size(); ++i)
        if (sm.in_types[i].element_type == kLiteRtElementTypeFloat32 &&
            (b.mi_audio < 0 || sm.in_elems[i] > sm.in_elems[b.mi_audio]))
          b.mi_audio = (int)i;
    if (b.mi_audio < 0) {
      std::printf("FATAL %s has no float32 audio input\n", b.mel->role.c_str());
      return false;
    }
    b.A = sm.in_elems[b.mi_audio];
    b.T = se.out_elems.empty() ? 0 : se.out_elems[0] / 640;
    b.Tm = 8 * b.T;
    b.secs = (int)(b.Tm / 100);
    b.mi_valid = Pick(sm, true, {"n_valid", "valid", "num_samples", "args_1"},
                      1, "valid samples");
    b.mo_feat = Pick(sm, false, {"features"}, 128 * b.Tm, "features");
    b.mo_melmask = Pick(sm, false, {"mel_mask"}, b.Tm, "mel_mask");
    b.mo_framemask = Pick(sm, false, {"frame_mask"}, b.T, "frame_mask");
    b.ei_feat = Pick(se, true, {"features", "args_0"}, 128 * b.Tm, "features");
    b.ei_melmask = Pick(se, true, {"mel_mask", "args_1"}, b.Tm, "mel_mask");
    b.eo_enc = Pick(se, false, {"enc", "output_0"}, b.T * 640, "enc");
    if (b.mi_audio == b.mi_valid || b.ei_feat == b.ei_melmask) {
      std::printf(
          "FATAL ambiguous tensor binding (names not in the contract)\n");
      return false;
    }
    if (sm.in_types[b.mi_valid].element_type != kLiteRtElementTypeInt32) {
      std::printf("FATAL the valid-samples input must be int32\n");
      return false;
    }
    if (b.T == 0 || b.A < 160 * b.Tm) {
      std::printf(
          "FATAL %s audio input %zu < 160 x %zu mel frames, or no encoder "
          "frames\n",
          b.mel->role.c_str(), b.A, b.Tm);
      return false;
    }
    b.audio_win.assign(b.A, 0.f);
    b.feat.assign(128 * b.Tm, 0.f);
    b.melmask.assign(b.Tm, 0.f);
    b.framemask.assign(b.T, 0.f);
    b.encv.assign(b.T * 640, 0.f);
    bk.push_back(std::move(b));
    return true;
  };

  for (const auto& b : bindings) {
    if (!add_bucket(b.encoder, b.mel, b.signature))
      throw std::runtime_error("Invalid bucket " + b.signature);
  }
  if (bk[0].A < (size_t)win) {
    std::printf("FATAL mel30 audio input %zu < window %ld\n", bk[0].A, win);
    throw std::runtime_error("Invalid decoder or bucket binding");
  }
  std::vector<size_t> by_size(bk.size());
  for (size_t i = 0; i < bk.size(); ++i) by_size[i] = i;
  std::sort(by_size.begin(), by_size.end(),
            [&](size_t a, size_t b) { return bk[a].A < bk[b].A; });
  for (size_t i = 1; i < by_size.size(); ++i)
    if (bk[by_size[i]].A == bk[by_size[i - 1]].A) {
      std::printf("FATAL two buckets with the same audio input %zu\n",
                  bk[by_size[i]].A);
      throw std::runtime_error("Invalid decoder or bucket binding");
    }
  // the smallest bucket whose mel audio input holds the window (the 30 s pair
  // holds every window)
  auto pick_bucket = [&](long n) -> size_t {
    for (size_t i : by_size)
      if ((long)bk[i].A >= n) return i;
    return 0;
  };
  std::vector<float> dec_out(640), h(1280), c(1280),
      logits(kVocab + kDurations);
  double mel_run = 0, enc_run = 0, loop_run = 0;
  // one window: mel<b> (+ timing) -> encoder<b> (+ timing) -> loop; returns the
  // window's record pieces
  struct Win {
    long samples = 0;
    int bucket = 30, T = kT30, mel_valid = 0, enc_valid = 0, steps = 0,
        cap_hits = 0, max_run = 0;
    bool eos = false;
    size_t nonfinite = 0, nonfinite_all = 0;
    double mel_ms = 0, enc_ms = 0, dec_ms = 0, mel_run_ms = 0, enc_run_ms = 0,
           dec_run_ms = 0;
    Clock::time_point t_mel0, t_enc1, t_dec0,
        t_dec1;  // mel start, encoder end, loop start, loop end
    std::vector<int> tok, frame, dur;
  };
  auto do_mel = [&](Bucket& b, const float* x, long n) -> double {
    auto t0 = Clock::now();
    std::fill(b.audio_win.begin(), b.audio_win.end(), 0.f);
    std::memcpy(b.audio_win.data(), x, n * 4);
    int32_t nv = (int32_t)n;
    Write(b.sm->ins[b.mi_audio], b.audio_win.data(), b.A * 4);
    Write(b.sm->ins[b.mi_valid], &nv, 4);
    mel_run = Run(*b.mel, *b.sm);
    Read(b.sm->outs[b.mo_feat], b.feat.data(), b.feat.size() * 4);
    Read(b.sm->outs[b.mo_melmask], b.melmask.data(), b.melmask.size() * 4);
    Read(b.sm->outs[b.mo_framemask], b.framemask.data(),
         b.framemask.size() * 4);
    return Ms(t0, Clock::now());
  };
  // the encoder output goes to dst (b.encv.size() floats): the bucket's own
  // encv in the serial pass, the queued window's copy in the pipelined one
  // (stage A writes the next window of the same bucket while stage B reads this
  // one)
  auto do_enc = [&](Bucket& b, float* dst) -> double {
    auto t0 = Clock::now();
    Write(b.se->ins[b.ei_feat], b.feat.data(), b.feat.size() * 4);
    Write(b.se->ins[b.ei_melmask], b.melmask.data(), b.melmask.size() * 4);
    enc_run = Run(*b.enc, *b.se);
    Read(b.se->outs[b.eo_enc], dst, b.encv.size() * 4);
    return Ms(t0, Clock::now());
  };
  auto predict = [&](int32_t tok) {
    Write(sp.ins[pi_tok], &tok, 4);
    Write(sp.ins[pi_h], h.data(), 1280 * 4);
    Write(sp.ins[pi_c], c.data(), 1280 * 4);
    loop_run += Run(dec, sp);
    Read(sp.outs[po_dec], dec_out.data(), 640 * 4);
    Read(sp.outs[po_h], h.data(), 1280 * 4);
    Read(sp.outs[po_c], c.data(), 1280 * 4);
  };
  auto do_loop = [&](const float* encv, size_t T, int valid_T,
                     Win& w) -> double {  // encv = [T, 640] of the window
    auto t0 = Clock::now();
    loop_run = 0;
    w.tok.clear();
    w.frame.clear();
    w.dur.clear();
    w.steps = 0;
    w.cap_hits = 0;
    w.max_run = 0;
    w.eos = false;
    std::fill(h.begin(), h.end(), 0.f);
    std::fill(c.begin(), c.end(), 0.f);
    predict(kBlank);
    int t = 0, on_frame = 0;
    const long max_steps =
        10L *
        (long)kT30;  // max_symbols_per_step (10) x 375 frames, in every bucket
    // argmax as torch / numpy: the first maximum, a NaN counts as the maximum
    // (the first NaN wins)
    auto argmax = [&](int lo, int n) {
      int bi = 0;
      for (int i = 1; i < n; ++i) {
        float v = logits[lo + i], m = logits[lo + bi];
        if (std::isnan(m)) break;
        if (std::isnan(v) || v > m) bi = i;
      }
      return bi;
    };
    while (t < valid_T && w.steps < max_steps) {
      ++w.steps;
      const int tt = std::min(t, (int)T - 1);
      Write(sj.ins[ji_enc], encv + (size_t)tt * 640, 640 * 4);
      Write(sj.ins[ji_dec], dec_out.data(), 640 * 4);
      loop_run += Run(dec, sj);
      Read(sj.outs[jo_log], logits.data(), logits.size() * 4);
      int tok = argmax(0, kVocab);
      int d = argmax(kVocab, kDurations);
      if (tok == kBlank && d == 0) d = 1;
      if (tok != kBlank) {
        w.tok.push_back(tok);
        w.frame.push_back(t);
        w.dur.push_back(d);
        if (eos >= 0 && tok == eos) {
          w.eos = true;
          break;
        }
        predict(tok);
      }
      if (d == 0) {
        on_frame += tok != kBlank ? 1 : 0;
        w.max_run = std::max(w.max_run, on_frame);
        if (max_symbols > 0 && on_frame >= max_symbols) {
          ++w.cap_hits;
          d = 1;
        }
      }
      if (d > 0) on_frame = 0;
      t += d;
    }
    w.dec_run_ms = loop_run;
    return Ms(t0, Clock::now());
  };
  // stage A of one window: mel<b> -> encoder<b> into encv (b.encv.size()
  // floats), the valid frames and the non-finite count
  auto mel_enc = [&](Bucket& b, const float* x, long n, Win& w, float* encv) {
    w.t_mel0 = Clock::now();
    w.samples = n;
    w.bucket = b.secs;
    w.T = (int)b.T;
    w.mel_ms = do_mel(b, x, n);
    w.mel_run_ms = mel_run;
    w.mel_valid = 0;
    for (float v : b.melmask) w.mel_valid += v > 0.5f;
    w.enc_valid = 0;
    for (float v : b.framemask) w.enc_valid += v > 0.5f;
    w.enc_ms = do_enc(b, encv);
    w.enc_run_ms = enc_run;
    w.nonfinite = 0;
    w.nonfinite_all = 0;
    for (size_t i = 0; i < b.encv.size(); ++i)
      if (!std::isfinite(encv[i])) {
        ++w.nonfinite_all;
        if (i / 640 < (size_t)w.enc_valid) ++w.nonfinite;
      }
    w.t_enc1 = Clock::now();
  };
  // stage B of one window: the TDT loop over its valid encoder frames
  auto dec_win = [&](const float* encv, size_t T, Win& w) {
    w.t_dec0 = Clock::now();
    w.dec_ms = do_loop(encv, T, w.enc_valid, w);
    w.t_dec1 = Clock::now();
  };
  auto run_window = [&](const float* x, long n, Win& w) {
    Bucket& b = bk[pick_bucket(n)];
    mel_enc(b, x, n, w, b.encv.data());
    dec_win(b.encv.data(), b.T, w);
  };

  jclass cls = j->GetObjectClass(stream);
  auto next = j->GetMethodID(cls, "readWindow", "([F)I");
  auto emit = j->GetMethodID(cls, "onWindow", "(Ljava/lang/String;)V");
  if (j->ExceptionCheck()) return;
  jfloatArray buffer = j->NewFloatArray(win);
  if (!buffer) return;
  std::vector<float> audio(win);
  while (true) {
    int count = j->CallIntMethod(stream, next, buffer);
    if (j->ExceptionCheck() || count == 0) break;
    if (count < 0 || count > win)
      throw std::runtime_error("Invalid window length");
    if (count < 320) continue;
    j->GetFloatArrayRegion(buffer, 0, count, audio.data());
    if (j->ExceptionCheck()) break;
    Win w;
    run_window(audio.data(), count, w);
    std::string json =
        "{\"tok\":" + JsonArr(w.tok) + ",\"frame\":" + JsonArr(w.frame) +
        ",\"dur\":" + JsonArr(w.dur) + ",\"samples\":" + std::to_string(count) +
        ",\"mel_ms\":" + std::to_string(w.mel_ms) +
        ",\"enc_ms\":" + std::to_string(w.enc_ms) +
        ",\"dec_ms\":" + std::to_string(w.dec_ms) + "}";
    jstring result = j->NewStringUTF(json.c_str());
    if (!result) break;
    j->CallVoidMethod(stream, emit, result);
    j->DeleteLocalRef(result);
    if (j->ExceptionCheck()) break;
  }
}
}  // namespace

extern "C" JNIEXPORT void JNICALL
Java_com_fluidspeech_demo_Transcription_nativeRun(JNIEnv* j, jobject stream,
                                                  jstring models, jstring libs,
                                                  jstring backend) {
  try {
    Transcribe(j, stream, Utf8(j, models), Utf8(j, libs), Utf8(j, backend));
  } catch (const std::exception& e) {
    if (!j->ExceptionCheck())
      j->ThrowNew(j->FindClass("java/lang/IllegalStateException"), e.what());
  }
}
