"""Convert the public datasets used for vocab/qwen4_mtp_it.txt into plain text for shifter_tools.build_mtp_vocab.

Run it in a directory holding the downloads listed in docs/mtp-vocab.md; it writes agent.txt, code.txt and
itconv.txt there (assistant side only; tool calls rewritten in the Qwen <tool_call> XML format).

  python -m shifter_tools.mtp_vocab_sources
"""
import json, re, random

def qwen_call(name, args):
    s = "<tool_call>\n<function=%s>\n" % name
    for k, v in args.items():
        if not isinstance(v, str): v = json.dumps(v, ensure_ascii=False)
        s += "<parameter=%s>\n%s\n</parameter>\n" % (k, v)
    return s + "</function>\n</tool_call>"

def main():
    random.seed(1)
    # 1. glaive function calling v2 (apache-2.0): assistant turns, calls rewritten in the Qwen XML tool-call format
    out = open("agent.txt", "w", encoding="utf-8"); nc = 0
    for ex in json.load(open("glaive.json")):
        for turn in re.split(r"\n\n\n(?=USER:|ASSISTANT:|FUNCTION RESPONSE:)", ex["chat"]):
            if not turn.startswith("ASSISTANT:"): continue
            t = turn[len("ASSISTANT:"):].replace("<|endoftext|>", "").strip()
            m = re.match(r"<functioncall>\s*(\{.*\})\s*$", t, re.S)
            if m:
                try:
                    raw = m.group(1)
                    name = re.search(r'"name":\s*"([^"]+)"', raw).group(1)
                    a = re.search(r'"arguments":\s*\'(.*)\'\s*\}\s*$', raw, re.S)
                    args = json.loads(a.group(1)) if a else json.loads(raw).get("arguments", {})
                    t = qwen_call(name, args); nc += 1
                except Exception:
                    continue
            out.write(t + "\n")
    out.close(); print("agent: tool calls", nc)

    # 2. code: nl2bash (shell), sql-create-context (SQL), python-codes-25k (python), as fenced blocks / tool calls
    out = open("code.txt", "w", encoding="utf-8")
    for ex in json.load(open("nl2bash.json")):
        out.write(qwen_call("terminal", {"command": ex["bash_code"]}) + "\n" if random.random() < 0.5 else "```bash\n%s\n```\n" % ex["bash_code"])
    for ex in json.load(open("sql.json")):
        out.write("```sql\n%s;\n```\n" % ex["answer"])
    for l in open("pycode.jsonl", encoding="utf-8"):
        out.write(json.loads(l)["output"] + "\n")
    out.close()

    # 3. Italian assistant conversations: assistant replies only
    out = open("itconv.txt", "w", encoding="utf-8"); n = 0
    for l in open("itconv.jsonl", encoding="utf-8"):
        for m in json.loads(l).get("conversation", []):
            if m.get("role") == "assistant" and m.get("content"):
                out.write(m["content"].strip() + "\n"); n += 1
    out.close(); print("itconv replies", n)


if __name__ == "__main__":
    main()
