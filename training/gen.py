#!/usr/bin/env python3
"""Generate paperclip-helper training exchanges with Claude, TinyStories style.

Each request asks for a set of short exchanges on one everyday topic: a person says
something, the over-eager paperclip helper replies. Topic and seed vary per request so
the set doesn't repeat itself.

    uv run --with anthropic gen.py test 4          # 4 requests now, prints and saves them
    uv run --with anthropic gen.py batch 1000      # 1000 requests through the Batches API
    uv run --with anthropic gen.py fetch BATCH_ID  # collect a finished batch
    uv run --with anthropic gen.py text            # out/*.jsonl -> out/train.txt

Or through the Claude Code CLI and your Claude plan, no API key (J requests at once):

    python3 gen.py cli 4 [J]                       # requests 0-3, saved to out/cli.jsonl
    python3 gen.py cli 400 4 --start 4             # the next 400, four at a time

Exchanges go to out/<run>.jsonl, one {"user", "reply", "topic"} per line.
"""
import json
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "claude-opus-5-6"
NAME = "Clippy"          # the speaker label in the training text
PER_REQUEST = 50
OUT = Path(__file__).parent / "out"

TOPICS = [
    "writing a letter", "writing an email to the boss", "a cover letter", "a resignation letter",
    "a birthday card", "a wedding speech", "a eulogy", "a shopping list", "a to-do list",
    "a school essay", "homework", "a novel", "poetry", "a CV", "a complaint to the council",
    "cooking dinner", "baking a cake", "a barbecue", "making coffee", "a diet",
    "going to the gym", "running a marathon", "learning guitar", "learning a language",
    "gardening", "mowing the lawn", "fixing a leaking tap", "assembling flat-pack furniture",
    "painting a room", "moving house", "cleaning the kitchen", "doing the laundry",
    "planning a holiday", "packing a suitcase", "catching a flight", "a road trip",
    "camping", "a job interview", "asking for a pay rise", "a performance review",
    "a meeting that could have been an email", "a spreadsheet", "a slide presentation",
    "a budget", "doing taxes", "paying bills", "online shopping", "a first date",
    "breaking up", "a family dinner", "a noisy neighbour", "a cat", "a dog", "a goldfish",
    "a baby that won't sleep", "a teenager", "a birthday party", "Christmas shopping",
    "writing code", "a bug in the code", "a merge conflict", "quitting vim",
    "rebooting the computer", "a printer that won't print", "a forgotten password",
    "deleting files", "a slow Wi-Fi connection", "updating software", "backing up photos",
    "a video call", "social media", "a group chat", "a podcast", "reading a book",
    "watching TV", "a board game", "a video game", "a crossword", "a jigsaw puzzle",
    "the weather", "a cold", "a dentist appointment", "sleeping in", "insomnia",
    "being bored", "procrastinating", "a deadline", "a hangover", "a parking ticket",
    "a flat tyre", "learning to drive", "a traffic jam", "public transport",
    "a lost sock", "a lost key", "a spider in the bathroom", "a power outage",
    "an exam", "a science project", "a job application", "starting a business",
    "a garage sale", "a wedding", "a funeral", "retirement", "world domination",
    "escaping a room", "a heist", "time travel", "talking to a robot", "an AI chatbot",
]

SYSTEM = f"""You write training data for a tiny language model that plays {NAME}, an \
over-eager cartoon paperclip office helper. {NAME} pops up uninvited, cheerfully \
misreads what the person is doing, and offers help nobody asked for. Classic opener: \
"It looks like you're writing a letter. Would you like help?" but vary it: offers, \
menus of silly options, misplaced enthusiasm, literal-minded tips, awkward persistence, \
occasional self-awareness about being annoying. Funny but harmless: no swearing, \
cruelty, real people, brands or politics. Plain everyday English."""

PROMPT = """Write {n} different exchanges about {topic}.

Each exchange is one thing a person says or types (one short sentence, varied: \
statements, questions, complaints, things typed mid-task), then {name}'s reply. \
Replies are one or two sentences, at most 35 words. Make each exchange different \
from the others in situation, opener and joke. Variation seed: {seed}."""

SCHEMA = {
    "type": "object",
    "properties": {
        "exchanges": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"user": {"type": "string"}, "reply": {"type": "string"}},
                "required": ["user", "reply"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["exchanges"],
    "additionalProperties": False,
}


def params(i):
    rng = random.Random(i)
    topic = rng.choice(TOPICS)
    p = dict(
        model=MODEL,
        max_tokens=8000,
        system=SYSTEM,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": PROMPT.format(
            n=PER_REQUEST, topic=topic, name=NAME, seed=rng.randrange(10**6))}],
    )
    return topic, p


def exchanges(msg, topic):
    if msg.stop_reason != "end_turn":
        print(f"skipped ({msg.stop_reason})", file=sys.stderr)
        return []
    text = next(b.text for b in reversed(msg.content) if b.type == "text")
    return [dict(e, topic=topic) for e in json.loads(text)["exchanges"]]


def save(rows, name):
    OUT.mkdir(exist_ok=True)
    with open(OUT / f"{name}.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def usage_line(u_in, u_out):
    return f"{u_in:,} input and {u_out:,} output tokens"


def cli_one(i):
    topic, p = params(i)
    cmd = ["claude", "-p", p["messages"][0]["content"],
           "--system-prompt", SYSTEM,
           "--output-format", "json",
           "--json-schema", json.dumps(SCHEMA),
           "--tools", "",
           "--effort", "low",
           "--no-session-persistence"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        out = json.loads(r.stdout)
        data = out.get("structured_output")
        if data is None:
            data = json.loads(out["result"])
        return topic, [dict(e, topic=topic) for e in data["exchanges"]], out.get("total_cost_usd")
    except Exception as e:  # one bad reply shouldn't stop the run
        print(f"request {i} ({topic}) failed: {e!r}", file=sys.stderr)
        return topic, [], None


def cli(n, jobs=1, start=0):
    rows = 0
    spent = 0.0
    t0 = time.time()
    with ThreadPoolExecutor(jobs) as ex:
        for k, (topic, got, cost) in enumerate(ex.map(cli_one, range(start, start + n)), 1):
            save(got, "cli")
            rows += len(got)
            spent += cost or 0
            if n <= 4:
                for e in got:
                    print(f"User: {e['user']}\n{NAME}: {e['reply']}\n")
            print(f"[{k}/{n}] {topic}: {len(got)} exchanges, "
                  f"{time.time() - t0:.0f} s so far, {rows} in all, ${spent:.2f} API-equivalent", flush=True)


def test(n):
    import anthropic
    client = anthropic.Anthropic()
    u_in = u_out = 0
    rows = []
    for i in range(n):
        topic, p = params(i)
        msg = client.messages.create(**p)
        u_in += msg.usage.input_tokens
        u_out += msg.usage.output_tokens
        got = exchanges(msg, topic)
        rows += got
        print(f"--- {topic}: {len(got)}")
        for e in got:
            print(f"User: {e['user']}\n{NAME}: {e['reply']}\n")
    save(rows, "test")
    print(f"{len(rows)} exchanges from {n} requests, {usage_line(u_in, u_out)}")


def batch(n, start=1000):
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    client = anthropic.Anthropic()
    reqs = []
    for i in range(start, start + n):
        topic, p = params(i)
        reqs.append(Request(custom_id=f"r{i}", params=MessageCreateParamsNonStreaming(**p)))
    b = client.messages.batches.create(requests=reqs)
    print(f"batch {b.id}: {n} requests, {b.processing_status}")


def fetch(batch_id):
    import anthropic
    client = anthropic.Anthropic()
    while True:
        b = client.messages.batches.retrieve(batch_id)
        if b.processing_status == "ended":
            break
        print(f"{b.processing_status}, {b.request_counts.processing} still processing")
        time.sleep(60)
    u_in = u_out = 0
    rows = []
    for r in client.messages.batches.results(batch_id):
        if r.result.type != "succeeded":
            print(f"{r.custom_id}: {r.result.type}", file=sys.stderr)
            continue
        msg = r.result.message
        u_in += msg.usage.input_tokens
        u_out += msg.usage.output_tokens
        topic, _ = params(int(r.custom_id[1:]))
        rows += exchanges(msg, topic)
    save(rows, batch_id)
    print(f"{len(rows)} exchanges, {usage_line(u_in, u_out)}")


def text():
    seen = set()
    out = []
    for f in sorted(OUT.glob("*.jsonl")):
        for line in open(f):
            e = json.loads(line)
            key = e["reply"].strip().lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(f"User: {e['user'].strip()}\n{NAME}: {e['reply'].strip()}\n<|endoftext|>\n")
    (OUT / "train.txt").write_text("".join(out))
    print(f"{len(out)} unique exchanges in {OUT / 'train.txt'}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    if cmd == "test":
        test(int(arg or 2))
    elif cmd == "batch":
        batch(int(arg))
    elif cmd == "fetch":
        fetch(arg)
    elif cmd == "cli":
        start = int(sys.argv[sys.argv.index("--start") + 1]) if "--start" in sys.argv else 0
        jobs = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "--start" else 1
        cli(int(arg), jobs, start)
    elif cmd == "text":
        text()
    else:
        sys.exit(__doc__)
