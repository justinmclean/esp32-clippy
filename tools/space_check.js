// Checks the browser code against the board's: the encoder against the tokenizers library,
// and whole replies against tools/space_check (llm.h with the board's sampler), token for
// token. Run tools/make_space_check.py first, then: node tools/space_check.js
const fs = require("fs"), path = require("path");
const dir = path.join(__dirname, "../space");
const C = require(path.join(dir, "clippy.js"));
const tokenizer = JSON.parse(fs.readFileSync(path.join(dir, "tokenizer.json"), "utf8"));
const encode = C.encoder(tokenizer);
let bad = 0, n = 0;
for (const l of fs.readFileSync(path.join(__dirname, "space_test/encode.txt"), "utf8").split("\n")) {
  if (!l) continue;
  const [text, ids] = JSON.parse(l), got = encode(text);
  n++;
  if (got.join(" ") !== ids.join(" ")) {
    if (bad++ < 5) console.log("encode differs:", JSON.stringify(text), "\n  want", ids.join(" "), "\n  got ", got.join(" "));
  }
}
console.log(`encoder: ${n - bad} of ${n} match`);
const buf = fs.readFileSync(path.join(__dirname, "../firmware/model/model.bin"));
const m = C.load(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length));
const chat = C.chat(m, tokenizer);
(async () => {
  let same = 0, total = 0;
  const rows = fs.readFileSync(path.join(dir, "check.txt"), "utf8").split("\n").filter(Boolean);
  const t0 = Date.now();
  for (const r of rows) {
    const [seed, line, want] = JSON.parse(r);
    const got = await chat.reply(line, C.rng(seed));
    total++;
    if (got.join(" ") === want.join(" ")) same++;
    else console.log(`reply ${seed} differs: ${JSON.stringify(line)}\n  want ${want.join(" ")}\n  got  ${got.join(" ")}`);
  }
  console.log(`replies: ${same} of ${total} match the board's code token for token (${((Date.now() - t0) / total / 1000).toFixed(2)} s a reply)`);
  process.exit(bad || same !== total ? 1 : 0);
})();
