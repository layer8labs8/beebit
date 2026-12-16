// Minimal Node.js (18+) client for `beebit serve` (zero external dependencies).
const URL = "http://127.0.0.1:11434/v1/chat/completions";
const prompt = process.argv.slice(2).join(" ") || "What is 2 + 2? Reply with just the number.";

const res = await fetch(URL, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    model: "beebit",
    messages: [{ role: "user", content: prompt }],
    temperature: 0.0,
    max_tokens: 64,
  }),
});

if (!res.ok) {
  console.error(`HTTP ${res.status}: ${await res.text()}`);
  process.exit(1);
}

const data = await res.json();
console.log(data.choices[0].message.content);
if (data.beebit_stats) {
  console.log(`\n[${data.beebit_stats.tok_s.toFixed(1)} tok/s | TTFT ${data.beebit_stats.ttft_ms.toFixed(1)} ms]`);
}
