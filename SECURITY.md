# Security Policy

## Supported Versions

Security fixes are released on the latest `0.9.x` release line.

| Version | Supported |
| --- | --- |
| `0.9.x` | Yes |
| `< 0.9.0` | No |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately via:
- GitHub Security Advisories (`Security` -> `Advisories` -> `Report a vulnerability` on this repository), or
- Email: **layer8labs8@gmail.com**

Include steps to reproduce, affected version/platform, and any proof-of-concept payload. We aim to acknowledge reports within 72 hours.

## Security Model (`beebit serve` / `beebit app`)

BeeBit's HTTP server is designed for **local loopback use by default** (`127.0.0.1:11434`):

1. **DNS Rebinding Protection (`Host` Header Validation):**
   - Every HTTP/1.1 request must include a single valid `Host` header.
   - Only loopback hosts (`localhost`, `*.localhost` such as `beebit.localhost`, `127.0.0.1`, `[::1]`), the server socket's bound local IP (when explicitly bound to a LAN interface), and hosts explicitly listed via `--allow-origin` / `BEEBIT_ORIGINS` are accepted. All other `Host` values return `403 Forbidden` before any endpoint runs.
2. **Strict `Origin` / CORS Enforcement:**
   - Wildcard `Access-Control-Allow-Origin: *` is never sent. Cross-site browser requests from non-loopback origins are rejected with `403 Forbidden` unless explicitly allowed via `--allow-origin` / `BEEBIT_ORIGINS`.
3. **LAN Admin Route Isolation:**
   - When exposing the server on a LAN (`--host 0.0.0.0`), mutating/admin `/api/beebit/*` routes (`pull`, `pull/status`, `hf`, `select`, `gpu`, `thermal`) are rejected with `403 Forbidden` for non-loopback peers unless `--api-key` (`BEEBIT_API_KEY`) is configured and verified via `Authorization: Bearer <key>`.
   - `/api/beebit/browse` (OS file picker dialog) is strictly restricted to loopback peers even when `--api-key` is set.
   - `/api/beebit/chats` (the saved chats) has the same restriction and also refuses every page that BeeBit did not serve itself, including those of other local programs and `--allow-origin`.
   - Phone access (`phone` button or `--phone`) is off by default. It listens separately on the computer's private address and needs a random 60-bit code on every request except the page itself. Only the computer can show or change the code. A phone can chat with the running model and nothing more: it cannot change the model, context, power or downloads. Traffic is plain HTTP, so use it on a trusted Wi-Fi.
4. **Download & Model Safety:**
   - `beebit pull` enforces HTTPS by default, rejects path-traversal filenames, and verifies SHA-256 digests for all built-in catalog models.
5. **Release Provenance & Verification:**
   - Official release archives (`v0.9.1+`) are built in GitHub Actions and attested with GitHub Build Provenance (`gh attestation verify <archive> --repo layer8labs8/beebit`) alongside `SHA256SUMS.txt`.
