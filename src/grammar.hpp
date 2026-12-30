// A request's grammar: tool calls or `response_format`, never both.
#pragma once
#include "json_grammar.hpp"
#include "sampler.hpp"
#include "tool_grammar.hpp"

#include <optional>

namespace eng {

struct Grammar {
  struct State {
    ToolGrammar::State tool;
    JsonGrammar::State json;
  };
  std::optional<ToolGrammar> tool;
  std::optional<JsonGrammar> json;

  void reset() {
    tool.reset();
    json.reset();
  }
  explicit operator bool() const { return tool || json; }
  State start() const {
    State s;
    if (tool)
      s.tool = tool->start();
    if (json)
      s.json = json->start();
    return s;
  }
  // The mask for the token after `s`; empty when anything goes.
  std::optional<Allow> allow(const State &s) const {
    auto wrap = [](auto mask) {
      const bool narrow = mask.narrow();
      return Allow{std::move(mask), narrow};
    };
    if (tool && ToolGrammar::active(s.tool))
      return wrap(tool->mask(s.tool));
    if (json && JsonGrammar::active(s.json))
      return wrap(json->mask(s.json));
    return std::nullopt;
  }
  bool advance(State &s, uint32_t tok) const {
    if (tool)
      return tool->advance(s.tool, tok);
    if (json)
      return json->advance(s.json, tok);
    return true;
  }
  void force(State &s, uint32_t tok) const {
    if (tool)
      tool->force(s.tool, tok);
    if (json)
      json->force(s.json, tok);
  }
};

} // namespace eng
