// Byte-level JSON grammar for `response_format` (json_object and a subset of json_schema).
//
// Follows tool_grammar.hpp, but is active from the start of the reply or, when the prompt leaves a
// thinking block open, from its `</think>`. It admits one JSON document that fits the node tree and,
// once that is closed, only a stop token. No special token can be part of the document, so nothing but
// max_tokens cuts it short.
//
// Limits against loops: 64 whitespace characters in a row, 64 nesting levels, 16 digits in the integer
// and in the fractional part, 3 in the exponent.
#pragma once
#include "tool_grammar.hpp"

#include <nlohmann/json.hpp>

#include <bitset>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace eng {

struct JsonNode {
  enum class Type : uint8_t { Object, Array, String, Integer, Number, Enum, Any };
  static constexpr size_t kMaxKeys = 64;   // Frame::used is a 64-bit set
  Type type = Type::Any;
  bool free = false;                  // Object: any key with any value
  std::vector<std::string> keys;      // Object: each key as written, quotes included
  std::vector<uint32_t> kids;         // Object: the node of each key
  std::vector<bool> required;         // Object: per key
  uint32_t items = 0;                 // Array: the node of its elements
  std::vector<std::string> values;    // Enum: each value as written
};

struct JsonSpec {
  std::vector<JsonNode> nodes;
  uint32_t root = 0;
  std::optional<uint32_t> thinkClose;   // `</think>`
  bool inThink = false;                 // the prompt leaves a thinking block open
};

// The "json" kind of a begin request's `grammar` (protocol in serve.cpp).
JsonSpec parse_json_spec(const nlohmann::json &gj);

class JsonGrammar {
public:
  struct Frame {
    uint8_t kind = 0, st = 0;
    uint8_t need = 0, lo = 0, hi = 0;   // String: pending UTF-8 continuation bytes
    uint16_t code = 0, digits = 0;      // String: \uXXXX; Number: digits
    uint32_t node = 0;                  // kAnyNode inside a free value
    uint64_t used = 0;                  // Object: keys already written
  };
  struct State {
    bool think = false, started = false, dead = false;
    uint8_t ws = 0;
    std::vector<Frame> stack;
    std::string buf;                    // partly written declared key or enum value
  };

  class Mask {
  public:
    bool operator()(uint32_t tok) const;
    bool narrow() const { return first_.count() < 64; }

  private:
    friend class JsonGrammar;
    Mask(const JsonGrammar &g, State s);
    const JsonGrammar *g_;
    State s_;
    std::bitset<256> first_;
  };

  JsonGrammar(const TokenBytes &vocab, JsonSpec spec, std::unordered_set<uint32_t> stops);

  State start() const;
  Mask mask(const State &s) const { return Mask(*this, s); }
  bool advance(State &s, uint32_t tok) const;
  void force(State &s, uint32_t tok) const;
  static bool active(const State &s) { return !s.think && !s.dead; }
  // One byte of the document; false if it cannot go there (s is then unusable). Public for the tests.
  bool step(State &s, unsigned char c) const;
  // The turn can end here: the document is complete.
  bool accepting(const State &s) const;

private:
  bool value(State &s, uint32_t node, unsigned char c) const;
  bool exactValue(const State &s) const;

  const TokenBytes &vocab_;
  JsonSpec spec_;
  std::unordered_set<uint32_t> stops_;
};

} // namespace eng
