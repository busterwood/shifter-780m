// JSON grammar tests (no GPU): `make test-json-grammar`.
// `json_grammar_test walk N` reads a grammar on stdin and writes N random documents separated by NUL,
// for tests/test_json_grammar.py to check with a real JSON parser.
#include "../src/grammar.hpp"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

using namespace eng;

static int failures = 0;
#define CHECK(cond)                                                                 \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      ++failures;                                                                   \
    }                                                                               \
  } while (0)

// Vocabulary: the 256 bytes (ids 0-255), the special tokens and a few multi-byte pieces.
constexpr uint32_t EOS = 256, THINK_CLOSE = 257, TOOL_CALL = 258, FIRST_PIECE = 259;
static const std::vector<std::string> kPieces{"{\"", "\":", "}\n", "\"}", "  ", "true", "}}", "```json", ""};

static TokenBytes makeVocab() {
  std::vector<std::string> bytes;
  for (int b = 0; b < 256; ++b)
    bytes.emplace_back(1, char(b));
  std::vector<bool> special(256, false);
  for (const char *p : {"<|im_end|>", "</think>", "<tool_call>"}) {
    bytes.push_back(p);
    special.push_back(true);
  }
  for (const auto &p : kPieces) {
    bytes.push_back(p);
    special.push_back(false);
  }
  TokenBytes t;
  t.set(bytes, special);
  return t;
}

static const TokenBytes vocab = makeVocab();

static JsonGrammar grammar(const std::string &spec) {
  return JsonGrammar(vocab, parse_json_spec(nlohmann::json::parse(spec)), {EOS});
}

// The whole document is accepted and the turn can end after it.
static bool ok(const JsonGrammar &g, const std::string &doc) {
  auto s = g.start();
  for (unsigned char c : doc)
    if (!g.advance(s, c))
      return false;
  return g.advance(s, EOS);
}
// No byte is refused, but the turn cannot end yet.
static bool partial(const JsonGrammar &g, const std::string &doc) {
  auto s = g.start();
  for (unsigned char c : doc)
    if (!g.advance(s, c))
      return false;
  return !g.advance(s, EOS);
}

static const char *kObject = R"({"nodes":[{"t":"object","free":true}],"root":0})";
// {"ok": boolean, "reason": string}
static const char *kVerdict = R"({"nodes":[{"t":"enum","values":["true","false"]},{"t":"string"},
  {"t":"object","keys":["\"ok\"","\"reason\""],"kids":[0,1],"required":[true,true]}],"root":2})";
static const char *kNested = R"({"nodes":[{"t":"integer"},{"t":"number"},
  {"t":"enum","values":["\"red\"","\"redder\"","1","12","null"]},{"t":"array","items":2},
  {"t":"object","keys":["\"n\"","\"x\"","\"e\""],"kids":[0,1,3],"required":[true,false,false]},
  {"t":"array","items":4}],"root":5})";

static void documents() {
  auto g = grammar(kObject);
  for (const char *d : {"{}", " \n{ }", "{\"a\":1}", "{\"a\": [1, -2.5, 1e+3, 0.0E-1, true, false, null, {}, []]}",
                        "{\"a\":{\"b\":{\"c\":[[[\"d\"]]]}},\"e\":\"\"}", "{\n  \"a\": 0,\n\t\"b\": -0\r\n}",
                        "{\"q\":\"\\\" \\\\ \\/ \\b \\f \\n \\r \\t \\u00e9\"}", "{\"é€\":\"ñ 日本 😀\"}",
                        "{\"a\":\"\\ud83d\\ude00\"}", "{\"a\":\"<tool_call> </think>\"}"})
    CHECK(ok(g, d));
  for (const char *d : {"[]", "1", "\"a\"", "true", "{,}", "{\"a\":1,}", "{\"a\" 1}", "{a:1}", "{'a':1}",
                        "{\"a\":01}", "{\"a\":1.}", "{\"a\":.5}", "{\"a\":+1}", "{\"a\":-}", "{\"a\":1e}",
                        "{\"a\":tru}", "{\"a\":nulp}", "{\"a\":[1,]}", "{\"a\":[1}", "{} {}", "{}x", "{}\n",
                        "```json", "{\"a\":\"\n\"}", "{\"a\":\"\\x\"}", "{\"a\":\"\\u12g4\"}",
                        "{\"a\":\"\\udc00\"}", "{\"a\":\"\\ud800x\"}", "{\"a\":\"\\ud800\\u0041\"}",
                        "{\"a\":\"\xc0\xaf\"}", "{\"a\":\"\xed\xa0\x80\"}", "{\"a\":\"\x80\"}",
                        "{\"a\":\"\xc3\"}", "{\"a\":\"\xf4\x90\x80\x80\"}", "{\"a\":12345678901234567}"})
    CHECK(!ok(g, d));
  for (const char *d : {"", "{", "{\"a\":1", "{\"a\":\"x", "{\"a\":[", "{\"a\":{}"})
    CHECK(partial(g, d));
  // Bounded whitespace and nesting
  CHECK(!ok(g, std::string(65, ' ') + "{}"));
  CHECK(ok(g, "{\"a\":" + std::string(63, '[') + std::string(63, ']') + "}"));
  CHECK(!ok(g, "{\"a\":" + std::string(64, '[') + std::string(64, ']') + "}"));

  auto v = grammar(kVerdict);
  CHECK(ok(v, "{\"ok\":true,\"reason\":\"fine\"}"));
  CHECK(ok(v, "{\"reason\": \"\", \"ok\": false}"));
  for (const char *d : {"{}", "{\"ok\":true}", "{\"ok\":1,\"reason\":\"\"}", "{\"ok\":true,\"reason\":null}",
                        "{\"ok\":true,\"ok\":true,\"reason\":\"\"}", "{\"ok\":true,\"reason\":\"\",\"x\":1}",
                        "{\"other\":1}", "[true]"})
    CHECK(!ok(v, d));

  auto n = grammar(kNested);
  CHECK(ok(n, "[]"));
  CHECK(ok(n, "[{\"n\":5}]"));
  CHECK(ok(n, "[{\"e\":[\"red\",\"redder\",1,12,null],\"x\":1.5e2,\"n\":-7},{\"n\":0}]"));
  CHECK(ok(n, "[{\"n\":1,\"e\":[1 ,12]}]"));
  for (const char *d : {"[{}]", "[{\"n\":1.5}]", "[{\"n\":\"1\"}]", "[{\"n\":1,\"e\":[2]}]",
                        "[{\"n\":1,\"e\":[123]}]", "[{\"n\":1,\"e\":[\"re\"]}]", "{\"n\":1}"})
    CHECK(!ok(n, d));

  // A root number or enum ends with the turn
  auto i = grammar(R"({"nodes":[{"t":"integer"}],"root":0})");
  CHECK(ok(i, "42"));
  CHECK(partial(i, "-"));
  CHECK(!ok(i, "4 2"));
  auto e = grammar(R"({"nodes":[{"t":"enum","values":["1","12"]}],"root":0})");
  CHECK(ok(e, "1") && ok(e, "12") && !ok(e, "2") && !ok(e, "123"));
}

static void tokens() {
  auto g = grammar(kObject);
  auto id = [](const std::string &p) {
    for (size_t i = 0; i < kPieces.size(); ++i)
      if (kPieces[i] == p)
        return FIRST_PIECE + uint32_t(i);
    return uint32_t(static_cast<unsigned char>(p[0]));
  };
  auto s = g.start();
  CHECK(!g.mask(s)(EOS));
  CHECK(!g.mask(s)(THINK_CLOSE) && !g.mask(s)(TOOL_CALL));
  CHECK(!g.mask(s)(id("```json")) && !g.mask(s)(id("")) && !g.mask(s)(100000));
  CHECK(g.mask(s).narrow() && g.mask(s)(id("{\"")));
  CHECK(g.advance(s, id("{\"")));
  CHECK(!g.mask(s).narrow());   // inside a key almost anything goes
  CHECK(g.advance(s, id("a")) && g.advance(s, id("\":")) && g.advance(s, id("1")));
  CHECK(!g.advance(s, id("}}")));       // a refused token does not move the state
  CHECK(!g.advance(s, id("}\n")));      // nothing after the object, not even a newline
  CHECK(g.advance(s, id("}")) && g.accepting(s) && g.mask(s)(EOS));
  for (uint32_t t = 0; t < vocab.size(); ++t)
    CHECK(g.mask(s)(t) == (t == EOS));   // object closed: only the end of the turn
  auto dead = s;
  g.force(dead, id("x"));               // a forced token that does not fit turns the grammar off
  CHECK(!JsonGrammar::active(dead));

  // Thinking: free up to `</think>`, constrained after it
  JsonSpec spec = parse_json_spec(nlohmann::json::parse(kObject));
  spec.thinkClose = THINK_CLOSE;
  spec.inThink = true;
  JsonGrammar t(vocab, spec, {EOS});
  auto st = t.start();
  CHECK(!JsonGrammar::active(st));
  CHECK(t.advance(st, id("x")) && t.advance(st, TOOL_CALL) && !JsonGrammar::active(st));
  t.force(st, THINK_CLOSE);
  CHECK(JsonGrammar::active(st) && !t.mask(st)(id("x")) && t.mask(st)(id("\n")) && t.mask(st)(id("{")));

  // The wrapper serve.cpp uses
  Grammar w;
  CHECK(!w && !w.allow(w.start()));
  w.json.emplace(t);
  auto ws = w.start();
  CHECK(w && !w.allow(ws));   // thinking
  w.force(ws, THINK_CLOSE);
  auto allow = w.allow(ws);
  CHECK(allow && (*allow)(id("{")) && !(*allow)(id("x")));
}

// Random walk over what the mask allows; past a size it steers towards closing.
static int walk(int n) {
  const std::string spec((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
  auto g = grammar(spec);
  std::mt19937 rng(1);
  for (int d = 0; d < n; ++d) {
    auto s = g.start();
    std::string out;
    for (;;) {
      auto mask = g.mask(s);
      std::vector<uint32_t> allowed;
      for (uint32_t t = 0; t <= EOS; ++t)
        if (mask(t))
          allowed.push_back(t);
      if (allowed.empty())
        return std::fprintf(stderr, "stuck after: %s\n", out.c_str()), 1;
      uint32_t tok = allowed[rng() % allowed.size()];
      // Structural bytes should come up often, not just as filler.
      if (rng() % 2)
        for (int tries = 0; tries < 8; ++tries) {
          const uint32_t c = static_cast<unsigned char>("\"\\{}[],:u01.e-tfn d8"[rng() % 20]);
          if (mask(c)) {
            tok = c;
            break;
          }
        }
      // Past the size, no whitespace filler: close if possible, else move on.
      if (out.size() > 60) {
        std::vector<uint32_t> solid;
        for (uint32_t c : allowed)
          if (c == EOS || (c != ' ' && c != '\n' && c != '\r' && c != '\t'))
            solid.push_back(c);
        if (!solid.empty())
          tok = solid[rng() % solid.size()];
      }
      if (out.size() > 60 || (tok == EOS))
        for (uint32_t c : {EOS, uint32_t('"'), uint32_t('}'), uint32_t(']')})
          if (mask(c)) {
            tok = c;
            break;
          }
      if (out.size() > 4000)
        return std::fprintf(stderr, "does not end: %s\n", out.c_str()), 1;
      if (!g.advance(s, tok))
        return std::fprintf(stderr, "mask and advance disagree\n"), 1;
      if (tok == EOS)
        break;
      out.push_back(char(tok));
    }
    std::fwrite(out.data(), 1, out.size(), stdout);
    std::fputc('\0', stdout);
  }
  return 0;
}

int main(int argc, char **argv) {
  if (argc > 2 && std::string(argv[1]) == "walk")
    return walk(std::atoi(argv[2]));
  documents();
  tokens();
  if (failures)
    std::fprintf(stderr, "%d checks failed\n", failures);
  else
    std::puts("json grammar: ok");
  return failures != 0;
}
