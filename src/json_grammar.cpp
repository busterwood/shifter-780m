#include "json_grammar.hpp"

#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace eng {

namespace {
constexpr uint32_t kAnyNode = 0xFFFFFFFFu;
constexpr size_t kMaxDepth = 64;
constexpr uint8_t kMaxWs = 64;
constexpr uint16_t kMaxDigits = 16, kMaxExpDigits = 3;

enum Kind : uint8_t { KObject, KArray, KString, KNumber, KInteger, KEnum };
// Object
enum : uint8_t { OFirst, ONext, OKey, OColon, OValue, OAfter };
// Array
enum : uint8_t { AFirst, ANext, AAfter };
// String
enum : uint8_t { SBody, SEsc, SHex, SLowSlash, SLowU, SLowHex };
// Number
enum : uint8_t { NSign, NZero, NInt, NDot, NFrac, NE, NESign, NExp };

bool isWs(unsigned char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }
bool isDigit(unsigned char c) { return c >= '0' && c <= '9'; }
int hexValue(unsigned char c) {
  if (isDigit(c)) return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}
bool startsWith(const std::string &whole, const std::string &prefix) {
  return whole.size() >= prefix.size() && whole.compare(0, prefix.size(), prefix) == 0;
}
bool numberComplete(uint8_t st) { return st == NZero || st == NInt || st == NFrac || st == NExp; }

// One byte inside a string: 0 = refused, 1 = goes on, 2 = the closing quote.
int stringByte(JsonGrammar::Frame &f, unsigned char c) {
  switch (f.st) {
  case SBody:
    if (f.need) {
      if (c < f.lo || c > f.hi)
        return 0;
      --f.need;
      f.lo = 0x80;
      f.hi = 0xBF;
      return 1;
    }
    if (c == '"')
      return 2;
    if (c == '\\') {
      f.st = SEsc;
      return 1;
    }
    if (c < 0x20)
      return 0;
    if (c < 0x80)
      return 1;
    // Strict UTF-8: no overlong forms, no surrogates, up to U+10FFFF.
    f.lo = 0x80;
    f.hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) f.need = 1;
    else if (c >= 0xE0 && c <= 0xEF) {
      f.need = 2;
      if (c == 0xE0) f.lo = 0xA0;
      if (c == 0xED) f.hi = 0x9F;
    } else if (c >= 0xF0 && c <= 0xF4) {
      f.need = 3;
      if (c == 0xF0) f.lo = 0x90;
      if (c == 0xF4) f.hi = 0x8F;
    } else
      return 0;
    return 1;
  case SEsc:
    if (c == 'u') {
      f.st = SHex;
      f.code = 0;
      f.digits = 0;
      return 1;
    }
    if (c != '"' && c != '\\' && c != '/' && c != 'b' && c != 'f' && c != 'n' && c != 'r' && c != 't')
      return 0;
    f.st = SBody;
    return 1;
  case SHex:
  case SLowHex: {
    const int h = hexValue(c);
    if (h < 0)
      return 0;
    // A low surrogate (DC00-DFFF) is allowed, and required, only after a high one.
    if (f.st == SLowHex && ((f.digits == 0 && h != 0xD) || (f.digits == 1 && h < 0xC)))
      return 0;
    if (f.st == SHex && f.digits == 1 && f.code == 0xD && h >= 0xC)
      return 0;
    f.code = uint16_t(f.code << 4 | h);
    if (++f.digits < 4)
      return 1;
    f.st = (f.st == SHex && f.code >= 0xD800 && f.code <= 0xDBFF) ? SLowSlash : SBody;
    return 1;
  }
  case SLowSlash:
    if (c != '\\')
      return 0;
    f.st = SLowU;
    return 1;
  case SLowU:
    if (c != 'u')
      return 0;
    f.st = SLowHex;
    f.code = 0;
    f.digits = 0;
    return 1;
  }
  return 0;
}

bool numberByte(JsonGrammar::Frame &f, unsigned char c) {
  const bool integer = f.kind == KInteger;
  auto digit = [&](uint16_t max) { return isDigit(c) && ++f.digits <= max; };
  auto to = [&](uint8_t st) {
    f.st = st;
    f.digits = 0;
    return true;
  };
  switch (f.st) {
  case NSign:
    if (!isDigit(c))
      return false;
    f.st = c == '0' ? NZero : NInt;
    f.digits = 1;
    return true;
  case NZero:
  case NInt:
    if (f.st == NInt && isDigit(c))
      return digit(kMaxDigits);
    if (!integer && c == '.')
      return to(NDot);
    if (!integer && (c == 'e' || c == 'E'))
      return to(NE);
    return false;
  case NDot:
    if (!isDigit(c))
      return false;
    f.st = NFrac;
    f.digits = 1;
    return true;
  case NFrac:
    if (c == 'e' || c == 'E')
      return to(NE);
    return digit(kMaxDigits);
  case NE:
    if (c == '+' || c == '-') {
      f.st = NESign;
      return true;
    }
    [[fallthrough]];
  case NESign:
    if (!isDigit(c))
      return false;
    f.st = NExp;
    f.digits = 1;
    return true;
  case NExp:
    return digit(kMaxExpDigits);
  }
  return false;
}
} // namespace

JsonSpec parse_json_spec(const nlohmann::json &gj) {
  using Type = JsonNode::Type;
  static const std::unordered_map<std::string, Type> types{
      {"object", Type::Object},   {"array", Type::Array}, {"string", Type::String}, {"integer", Type::Integer},
      {"number", Type::Number},   {"enum", Type::Enum},   {"any", Type::Any}};
  JsonSpec spec;
  spec.root = gj.at("root").get<uint32_t>();
  if (gj.contains("think_close") && !gj["think_close"].is_null())
    spec.thinkClose = gj["think_close"].get<uint32_t>();
  spec.inThink = gj.value("in_think", false);
  for (const auto &nj : gj.at("nodes")) {
    JsonNode n;
    n.type = types.at(nj.at("t").get<std::string>());
    n.free = nj.value("free", false);
    n.keys = nj.value("keys", std::vector<std::string>{});
    n.kids = nj.value("kids", std::vector<uint32_t>{});
    n.required = nj.value("required", std::vector<bool>{});
    n.items = nj.value("items", 0u);
    n.values = nj.value("values", std::vector<std::string>{});
    spec.nodes.push_back(std::move(n));
  }
  return spec;
}

JsonGrammar::JsonGrammar(const TokenBytes &vocab, JsonSpec spec, std::unordered_set<uint32_t> stops)
    : vocab_(vocab), spec_(std::move(spec)), stops_(std::move(stops)) {
  if (!vocab_.loaded())
    throw std::runtime_error("json grammar needs the token table");
  if (spec_.thinkClose && *spec_.thinkClose >= vocab_.size())
    throw std::runtime_error("json grammar: token id out of range");
  const size_t n = spec_.nodes.size();
  if (spec_.root >= n)
    throw std::runtime_error("json grammar: bad root node");
  for (const auto &nd : spec_.nodes) {
    if (nd.keys.size() != nd.kids.size() || nd.keys.size() != nd.required.size() ||
        nd.keys.size() > JsonNode::kMaxKeys)
      throw std::runtime_error("json grammar: bad object node");
    for (uint32_t k : nd.kids)
      if (k >= n)
        throw std::runtime_error("json grammar: node out of range");
    if (nd.type == JsonNode::Type::Array && nd.items >= n)
      throw std::runtime_error("json grammar: node out of range");
    if (nd.type == JsonNode::Type::Enum && nd.values.empty())
      throw std::runtime_error("json grammar: empty enum");
  }
}

JsonGrammar::State JsonGrammar::start() const {
  State s;
  s.think = spec_.inThink;
  return s;
}

// The first byte of a value of node `node`.
bool JsonGrammar::value(State &s, uint32_t node, unsigned char c) const {
  const JsonNode *nd = node == kAnyNode ? nullptr : &spec_.nodes[node];
  if (nd && nd->type == JsonNode::Type::Any) {
    nd = nullptr;
    node = kAnyNode;
  }
  auto is = [&](JsonNode::Type t) { return !nd || nd->type == t; };
  Frame f;
  f.node = node;
  if (c == '{' && is(JsonNode::Type::Object)) {
    f.kind = KObject;
    f.st = OFirst;
  } else if (c == '[' && is(JsonNode::Type::Array)) {
    f.kind = KArray;
    f.st = AFirst;
  } else if (c == '"' && is(JsonNode::Type::String)) {
    f.kind = KString;
    f.st = SBody;
  } else if ((c == '-' || isDigit(c)) && (is(JsonNode::Type::Number) || is(JsonNode::Type::Integer))) {
    f.kind = nd && nd->type == JsonNode::Type::Integer ? KInteger : KNumber;
    f.st = c == '-' ? NSign : (c == '0' ? NZero : NInt);
    f.digits = c == '-' ? 0 : 1;
  } else if (nd && nd->type == JsonNode::Type::Enum) {
    f.kind = KEnum;
    s.buf.clear();
    s.stack.push_back(f);
    return step(s, c);
  } else if (!nd && (c == 't' || c == 'f' || c == 'n')) {
    // true / false / null in a free value
    f.kind = KEnum;
    s.buf.assign(1, char(c));
    s.stack.push_back(f);
    return true;
  } else
    return false;
  if ((f.kind == KObject || f.kind == KArray) && s.stack.size() >= kMaxDepth)
    return false;
  s.stack.push_back(f);
  return true;
}

static const std::vector<std::string> kLiterals{"true", "false", "null"};

bool JsonGrammar::exactValue(const State &s) const {
  const Frame &f = s.stack.back();
  const auto &values = f.node == kAnyNode ? kLiterals : spec_.nodes[f.node].values;
  for (const auto &v : values)
    if (v == s.buf)
      return true;
  return false;
}

bool JsonGrammar::step(State &s, unsigned char c) const {
  for (;;) {
    if (s.stack.empty()) {
      if (s.started)
        return false;
      if (isWs(c))
        return ++s.ws <= kMaxWs;
      s.ws = 0;
      s.started = true;
      return value(s, spec_.root, c);
    }
    Frame &f = s.stack.back();
    if (f.kind == KString) {
      s.ws = 0;
      const int r = stringByte(f, c);
      if (r == 2)
        s.stack.pop_back();
      return r != 0;
    }
    if (f.kind == KNumber || f.kind == KInteger) {
      if (numberByte(f, c))
        return true;
      if (!numberComplete(f.st))
        return false;
      s.stack.pop_back();   // the byte belongs to the container
      continue;
    }
    if (f.kind == KEnum) {
      const auto &values = f.node == kAnyNode ? kLiterals : spec_.nodes[f.node].values;
      s.buf.push_back(char(c));
      bool prefix = false, exact = false, longer = false;
      for (const auto &v : values)
        if (startsWith(v, s.buf)) {
          prefix = true;
          (v.size() == s.buf.size() ? exact : longer) = true;
        }
      if (prefix) {
        if (exact && !longer) {
          s.stack.pop_back();
          s.buf.clear();
        }
        return true;
      }
      s.buf.pop_back();
      if (!exactValue(s))
        return false;
      s.stack.pop_back();
      s.buf.clear();
      continue;
    }
    const JsonNode *nd = f.node == kAnyNode ? nullptr : &spec_.nodes[f.node];
    const bool freeObject = !nd || nd->free;
    if (f.kind == KObject && f.st == OKey) {   // a declared key, byte by byte
      s.buf.push_back(char(c));
      for (size_t i = 0; i < nd->keys.size(); ++i) {
        if ((f.used >> i & 1) || !startsWith(nd->keys[i], s.buf))
          continue;
        if (nd->keys[i].size() == s.buf.size()) {
          // Keys end at their only unescaped quote, so none is a prefix of another.
          f.used |= uint64_t(1) << i;
          f.code = uint16_t(i);
          f.st = OColon;
          s.buf.clear();
        }
        return true;
      }
      return false;
    }
    if (isWs(c))
      return ++s.ws <= kMaxWs;
    s.ws = 0;
    if (f.kind == KArray) {
      const uint32_t items = nd ? nd->items : kAnyNode;
      if (c == ']' && f.st != ANext) {
        s.stack.pop_back();
        return true;
      }
      if (f.st == AAfter) {
        if (c != ',')
          return false;
        f.st = ANext;
        return true;
      }
      f.st = AAfter;
      return value(s, items, c);
    }
    // Object
    auto requiredDone = [&] {
      if (freeObject)
        return true;
      for (size_t i = 0; i < nd->keys.size(); ++i)
        if (nd->required[i] && !(f.used >> i & 1))
          return false;
      return true;
    };
    auto keyLeft = [&] {
      if (freeObject)
        return true;
      for (size_t i = 0; i < nd->keys.size(); ++i)
        if (!(f.used >> i & 1))
          return true;
      return false;
    };
    switch (f.st) {
    case OFirst:
    case ONext:
      if (c == '}' && f.st == OFirst && requiredDone()) {
        s.stack.pop_back();
        return true;
      }
      if (c != '"' || !keyLeft())
        return false;
      if (freeObject) {
        f.st = OColon;
        Frame key;
        key.kind = KString;
        key.st = SBody;
        key.node = kAnyNode;
        s.stack.push_back(key);
      } else {
        f.st = OKey;
        s.buf.assign(1, '"');
      }
      return true;
    case OColon:
      if (c != ':')
        return false;
      f.st = OValue;
      return true;
    case OValue: {
      const uint32_t kid = freeObject ? kAnyNode : nd->kids[f.code];
      f.st = OAfter;
      return value(s, kid, c);
    }
    case OAfter:
      if (c == '}' && requiredDone()) {
        s.stack.pop_back();
        return true;
      }
      if (c != ',' || !keyLeft())
        return false;
      f.st = ONext;
      return true;
    }
    return false;
  }
}

bool JsonGrammar::accepting(const State &s) const {
  if (s.think || !s.started)
    return false;
  if (s.stack.empty())
    return true;
  if (s.stack.size() != 1)
    return false;
  const Frame &f = s.stack.back();   // a root number or enum has no closing byte
  if (f.kind == KNumber || f.kind == KInteger)
    return numberComplete(f.st);
  return f.kind == KEnum && exactValue(s);
}

bool JsonGrammar::advance(State &s, uint32_t tok) const {
  if (s.dead)
    return true;
  if (s.think) {
    if (spec_.thinkClose && tok == *spec_.thinkClose)
      s.think = false;
    return true;
  }
  if (stops_.count(tok))
    return accepting(s);
  if (tok >= vocab_.size() || vocab_.special(tok))
    return false;
  const std::string &b = vocab_.bytes(tok);
  if (b.empty())
    return false;
  State t = s;
  for (unsigned char c : b)
    if (!step(t, c))
      return false;
  s = std::move(t);
  return true;
}

void JsonGrammar::force(State &s, uint32_t tok) const {
  if (!advance(s, tok))
    s.dead = true;
}

JsonGrammar::Mask::Mask(const JsonGrammar &g, State s) : g_(&g), s_(std::move(s)) {
  State t;
  for (int b = 0; b < 256; ++b) {
    t = s_;
    if (g.step(t, static_cast<unsigned char>(b)))
      first_.set(size_t(b));
  }
}

bool JsonGrammar::Mask::operator()(uint32_t tok) const {
  if (g_->stops_.count(tok))
    return g_->accepting(s_);
  if (tok >= g_->vocab_.size() || g_->vocab_.special(tok))
    return false;
  const std::string &b = g_->vocab_.bytes(tok);
  if (b.empty() || !first_.test(static_cast<unsigned char>(b[0])))
    return false;
  // The mask is asked about hundreds of thousands of tokens: reuse the scratch state instead of
  // allocating for each one.
  thread_local State t;
  t = s_;
  for (unsigned char c : b)
    if (!g_->step(t, c))
      return false;
  return true;
}

} // namespace eng
