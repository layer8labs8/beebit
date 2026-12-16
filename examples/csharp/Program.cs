// Minimal C# (.NET 8+) client for `beebit serve` (zero external NuGet packages).
using System.Net.Http;
using System.Text;
using System.Text.Json;

var prompt = args.Length > 0 ? string.Join(" ", args) : "What is 2 + 2? Reply with just the number.";
using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(2) };

var payload = JsonSerializer.Serialize(new
{
    model = "beebit",
    messages = new[] { new { role = "user", content = prompt } },
    temperature = 0.0,
    max_tokens = 64,
});

using var resp = await http.PostAsync(
    "http://127.0.0.1:11434/v1/chat/completions",
    new StringContent(payload, Encoding.UTF8, "application/json")
);
resp.EnsureSuccessStatusCode();

using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync());
Console.WriteLine(doc.RootElement.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString());
