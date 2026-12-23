// Copyright (c) MLLM Team.
// Licensed under the MIT License.
#pragma once
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>
#include "mllm/models/ARGeneration.hpp"
#include "mllm/models/spark2_5/unicode_ranges.hpp"
#include "mllm/preprocessor/StreamingUtf8Decoder.hpp"
#include "mllm/preprocessor/tokenizers/BPE.hpp"
#include "mllm/preprocessor/tokenizers/Unicode.hpp"

namespace mllm::models::spark2_5 {

inline std::u32string utf8ToU32(std::string_view text) {
  std::u32string out;
  out.reserve(text.size());
  size_t i = 0;
  while (i < text.size()) {
    const auto b0 = static_cast<unsigned char>(text[i]);
    if (b0 < 0x80) {
      out.push_back(static_cast<char32_t>(b0));
      ++i;
    } else if ((b0 & 0xE0) == 0xC0 && i + 1 < text.size() && (static_cast<unsigned char>(text[i + 1]) & 0xC0) == 0x80) {
      const char32_t cp = (static_cast<char32_t>(b0 & 0x1F) << 6) | static_cast<char32_t>(static_cast<unsigned char>(text[i + 1]) & 0x3F);
      if (cp >= 0x80) {
        out.push_back(cp);
        i += 2;
      } else {
        out.push_back(U'\uFFFD');
        ++i;
      }
    } else if ((b0 & 0xF0) == 0xE0 && i + 2 < text.size() && (static_cast<unsigned char>(text[i + 1]) & 0xC0) == 0x80
               && (static_cast<unsigned char>(text[i + 2]) & 0xC0) == 0x80) {
      const char32_t cp = (static_cast<char32_t>(b0 & 0x0F) << 12)
                          | (static_cast<char32_t>(static_cast<unsigned char>(text[i + 1]) & 0x3F) << 6)
                          | static_cast<char32_t>(static_cast<unsigned char>(text[i + 2]) & 0x3F);
      if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) {
        out.push_back(cp);
        i += 3;
      } else {
        out.push_back(U'\uFFFD');
        ++i;
      }
    } else if ((b0 & 0xF8) == 0xF0 && i + 3 < text.size() && (static_cast<unsigned char>(text[i + 1]) & 0xC0) == 0x80
               && (static_cast<unsigned char>(text[i + 2]) & 0xC0) == 0x80
               && (static_cast<unsigned char>(text[i + 3]) & 0xC0) == 0x80) {
      const char32_t cp = (static_cast<char32_t>(b0 & 0x07) << 18)
                          | (static_cast<char32_t>(static_cast<unsigned char>(text[i + 1]) & 0x3F) << 12)
                          | (static_cast<char32_t>(static_cast<unsigned char>(text[i + 2]) & 0x3F) << 6)
                          | static_cast<char32_t>(static_cast<unsigned char>(text[i + 3]) & 0x3F);
      if (cp >= 0x10000 && cp <= 0x10FFFF) {
        out.push_back(cp);
        i += 4;
      } else {
        out.push_back(U'\uFFFD');
        ++i;
      }
    } else {
      out.push_back(U'\uFFFD');
      ++i;
    }
  }
  return out;
}

inline std::string u32ToUtf8(std::u32string_view text) {
  std::string out;
  out.reserve(text.size());
  for (char32_t cp : text) {
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.append("\xEF\xBF\xBD");
    }
  }
  return out;
}

// The official pipeline first isolates numeric runs and CJK runs, then applies
// its ordered word/punctuation/whitespace alternatives, then isolates digits.
// Operates on UTF-32 code points so supplementary characters stay intact on
// platforms with 16-bit wchar_t.
inline std::vector<std::u32string> sparkPieces(const std::u32string& text) {
  auto number = [](char32_t c) { return (unicodeFlags(static_cast<uint32_t>(c)) & 16) != 0; };
  auto cjk = [](char32_t c) { return (c >= 0x4e00 && c <= 0x9fa5) || (c >= 0x3040 && c <= 0x30ff); };
  std::vector<std::u32string> numeric, blocks, words, result;
  size_t i = 0;
  while (i < text.size()) {
    size_t b = i++;
    if (number(text[b])) {
      while (i < text.size() && i - b < 3 && number(text[i])) { ++i; }
    } else {
      while (i < text.size() && !number(text[i])) { ++i; }
    }
    numeric.push_back(text.substr(b, i - b));
  }
  for (const auto& t : numeric) {
    i = 0;
    while (i < t.size()) {
      size_t b = i++;
      bool kind = cjk(t[b]);
      while (i < t.size() && cjk(t[i]) == kind) { ++i; }
      blocks.push_back(t.substr(b, i - b));
    }
  }
  auto letter = [](char32_t c) { return (unicodeFlags(static_cast<uint32_t>(c)) & 1) != 0; };
  auto mark = [](char32_t c) { return (unicodeFlags(static_cast<uint32_t>(c)) & 2) != 0; };
  auto punct = [](char32_t c) { return (unicodeFlags(static_cast<uint32_t>(c)) & 12) != 0; };
  auto space = [](char32_t c) { return (unicodeFlags(static_cast<uint32_t>(c)) & 64) != 0; };
  auto asciiLetter = [](char32_t c) { return (c >= U'A' && c <= U'Z') || (c >= U'a' && c <= U'z'); };
  const std::u32string asciiPunct = U"!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
  for (const auto& t : blocks) {
    std::u32string unmatched;
    i = 0;
    while (i < t.size()) {
      size_t b = i, e = i;
      bool matched = true;
      if (asciiPunct.find(t[i]) != std::u32string::npos && i + 1 < t.size() && asciiLetter(t[i + 1])) {
        e = i + 2;
        while (e < t.size() && asciiLetter(t[e])) { ++e; }
      } else {
        // [^\r\n\p{L}\p{P}\p{S}]? [\p{L}\p{M}]+
        size_t p = i;
        if (t[p] != U'\r' && t[p] != U'\n' && !letter(t[p]) && !punct(t[p])) { ++p; }
        if (p < t.size() && (letter(t[p]) || mark(t[p]))) {
          e = p + 1;
          while (e < t.size() && (letter(t[e]) || mark(t[e]))) { ++e; }
        } else if (letter(t[i]) || mark(t[i])) {
          e = i + 1;
          while (e < t.size() && (letter(t[e]) || mark(t[e]))) { ++e; }
        } else {
          p = i + (t[i] == U' ' ? 1 : 0);
          if (p < t.size() && punct(t[p])) {
            e = p + 1;
            while (e < t.size() && punct(t[e])) { ++e; }
          } else if (t[i] == U'\r' || t[i] == U'\n') {
            e = i + 1;
          } else if (space(t[i])) {
            e = i + 1;
            while (e < t.size() && space(t[e])) { ++e; }
            if (e < t.size() && e - i > 1) { --e; }  // \s+(?!\S) precedes \s+
          } else {
            e = i + 1;
            matched = false;
          }
        }
      }
      if (!matched) {
        unmatched += t.substr(b, e - b);
      } else {
        if (!unmatched.empty()) {
          words.push_back(std::move(unmatched));
          unmatched.clear();
        }
        words.push_back(t.substr(b, e - b));
      }
      i = e;
    }
    if (!unmatched.empty()) { words.push_back(std::move(unmatched)); }
  }
  for (const auto& t : words) {
    i = 0;
    while (i < t.size()) {
      size_t b = i++;
      if (!(unicodeFlags(static_cast<uint32_t>(t[b])) & 16)) {
        while (i < t.size() && !(unicodeFlags(static_cast<uint32_t>(t[i])) & 16)) { ++i; }
      }
      result.push_back(t.substr(b, i - b));
    }
  }
  return result;
}

struct SparkMessage {
  std::string prompt;
  std::string system;
  bool enable_thinking = true;
};

class SparkTokenizer {
 public:
  explicit SparkTokenizer(const std::string& path) {
    preprocessor::makeBytes2UnicodeMap(bytes_to_unicode_);
    for (auto [b, c] : bytes_to_unicode_) { unicode_to_bytes_[c] = b; }
    std::ifstream f(path);
    if (!f) { throw std::invalid_argument("Cannot read Spark tokenizer"); }
    const auto j = nlohmann::json::parse(f);
    const auto expected = nlohmann::json::parse(
        R"SPARK({"pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": "\\p{N}{1,3}"}, "behavior": "Isolated", "invert": false}, {"type": "Split", "pattern": {"Regex": "[一-龥぀-ゟ゠-ヿ]+"}, "behavior": "Isolated", "invert": false}, {"type": "Split", "pattern": {"Regex": "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+|[\r\n]|\\s+(?!\\S)|\\s+"}, "behavior": "Isolated", "invert": false}, {"type": "Digits", "individual_digits": true}, {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}]}, "normalizer": {"type": "Sequence", "normalizers": []}, "post_processor": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true}, "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true}})SPARK");
    for (const auto& [key, value] : expected.items()) {
      if (j.at(key) != value) { throw std::invalid_argument("Unsupported Spark tokenizer pipeline: " + key); }
    }
    if (j.at("model").at("type") != "BPE" || j.at("model").value("ignore_merges", false)
        || j.at("model").value("byte_fallback", false)) {
      throw std::invalid_argument("Unsupported Spark BPE configuration");
    }
    if (!bpe_.initFromSentencePieceJson(path)) { throw std::invalid_argument("Invalid Spark BPE vocabulary"); }
    for (const auto& t : j.at("added_tokens")) {
      const auto content = t.at("content").get<std::string>();
      const int64_t id = t.at("id");
      if (t.value("lstrip", false) || t.value("rstrip", false) || t.value("single_word", false) || t.value("normalized", false)) {
        throw std::invalid_argument("Unsupported Spark added-token attributes");
      }
      added_.emplace_back(utf8ToU32(content), id);
      added_bytes_[id] = content;
    }
    for (const auto& [id, s] : std::vector<std::pair<int64_t, std::string>>{{0, "<｜start▁of▁sentence｜>"},
                                                                            {1, "<｜end▁of▁sentence｜>"},
                                                                            {3, "<think>"},
                                                                            {4, "</think>"},
                                                                            {130976, "<|Bot|>"}}) {
      if (!added_bytes_.contains(id) || added_bytes_.at(id) != s) {
        throw std::invalid_argument("Incompatible Spark special tokens");
      }
    }
    std::sort(added_.begin(), added_.end(), [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
  }
  static std::string applyChatTemplate(const SparkMessage& m) {
    if (m.prompt.empty()) { throw std::invalid_argument("Spark prompt must not be empty"); }
    std::string s = "<｜start▁of▁sentence｜><|System|>\nyou are a helpful assistant.";
    if (!m.system.empty()) { s += "\n\n" + m.system; }
    return s + "<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|User|>" + m.prompt
           + "<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|>" + (m.enable_thinking ? "<think>" : "</think>");
  }
  std::vector<int64_t> encode(const std::string& text) {
    const auto u32 = utf8ToU32(text);
    std::vector<int64_t> ids;
    auto normal = [&](size_t b, size_t e) {
      for (const auto& p : sparkPieces(u32.substr(b, e - b))) {
        std::wstring mapped;
        for (unsigned char c : u32ToUtf8(p)) { mapped += bytes_to_unicode_.at(c); }
        for (const auto& t : bpe_._bpe(mapped)) { ids.push_back(bpe_._lookup_vocab(t)); }
      }
    };
    size_t b = 0, i = 0;
    while (i < u32.size()) {
      const std::pair<std::u32string, int64_t>* match = nullptr;
      for (const auto& t : added_) {
        if (u32.compare(i, t.first.size(), t.first) == 0) {
          match = &t;
          break;
        }
      }
      if (!match) {
        ++i;
        continue;
      }
      normal(b, i);
      ids.push_back(match->second);
      i += match->first.size();
      b = i;
    }
    normal(b, u32.size());
    return ids;
  }
  std::string detokenizeBytes(int64_t id) {
    if (added_bytes_.contains(id)) { return added_bytes_.at(id); }
    std::string s;
    for (auto c : bpe_._lookup_inverse_vocab(id)) { s += static_cast<char>(unicode_to_bytes_.at(c)); }
    return s;
  }
  ARGenerationOutputPast convertMessage(const SparkMessage& m) {
    const auto ids = encode(applyChatTemplate(m));
    auto t = Tensor::empty({1, static_cast<int32_t>(ids.size())}, kInt64, kCPU).alloc();
    std::copy(ids.begin(), ids.end(), t.ptr<int64_t>());
    return {{"sequence", t}};
  }

 private:
  preprocessor::BPE bpe_;
  std::unordered_map<std::wint_t, wchar_t> bytes_to_unicode_;
  std::unordered_map<wchar_t, std::wint_t> unicode_to_bytes_;
  std::vector<std::pair<std::u32string, int64_t>> added_;
  std::unordered_map<int64_t, std::string> added_bytes_;
};
}  // namespace mllm::models::spark2_5
