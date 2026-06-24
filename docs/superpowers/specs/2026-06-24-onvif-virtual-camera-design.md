# ONVIF Virtual Camera — Design

**Date:** 2026-06-24
**Status:** Approved (autonomous design via auto-develop; coherence-reviewed with ONVIF/Protect domain refinements folded in)
**Depends on:** the NVENC RTSP-out server (`docs/superpowers/specs/2026-06-23-rtsp-out-server-design.md`), on `master`.

## Purpose

Expose the magnified RTSP stream (served by `GstRtspServerSink` at e.g.
`rtsp://<jetson-ip>:8554/evm`) as a **virtual ONVIF camera** so UniFi Protect
can discover and adopt it — Protect ingests third-party feeds via ONVIF, not
raw RTSP. The component is a standalone ONVIF *device* server: WS-Discovery so
Protect finds it, plus the ONVIF Device + Media SOAP operations Protect needs
to adopt it and learn the stream URI.

Unlike the Jetson/CUDA components, this is **pure Python networking** (stdlib
`http.server`, sockets, XML) — no GStreamer/CUDA — so the SOAP server and the
WS-Discovery responder are genuinely testable on x86 (localhost). The only part
not verifiable off-LAN is whether real UniFi Protect adopts it; that is a
documented on-device checklist.

Still a **visualization tool, not a medical breathing monitor** — disclaimer
carries over to the CLI.

## Architecture

Standalone, decoupled from the magnifier process. The operator runs two
processes: the magnifier serving RTSP (`evm_jetson.py … rtsp://0.0.0.0:8554/evm`)
and this ONVIF server advertising that URL. ONVIF advertising is orthogonal to
magnifying, so it does not touch the real-time GPU loop.

### Package `evm/onvif/`

- **`soap.py` — pure SOAP/XML response builders.** One function per operation,
  each taking an `OnvifDevice` config (+ request-derived values) and returning
  an XML body string. No sockets, no I/O — fully unit-testable. SOAP-version
  aware: a helper wraps a body in either a SOAP 1.1 (`text/xml`,
  `http://schemas.xmlsoap.org/soap/envelope/`) or SOAP 1.2
  (`application/soap+xml`, `http://www.w3.org/2003/05/soap-envelope`) envelope.
- **`discovery.py` — WS-Discovery.** A pure `build_probe_match(device, relates_to)`
  builder (returns the SOAP-over-UDP ProbeMatch envelope, echoing the Probe's
  `MessageID` in `RelatesTo`, Types `dn:NetworkVideoTransmitter tds:Device`,
  Scopes, and the device-service XAddr), plus a `WSDiscoveryResponder` that joins
  the multicast group `239.255.255.250:3702`, parses inbound `Probe` messages,
  and unicasts the ProbeMatch back to the sender. The builder is unit-testable;
  the responder is localhost-testable (send a Probe to a bound socket).
- **`server.py` — HTTP SOAP dispatcher + config.** An `OnvifDevice` dataclass
  (identity + `stream_uri` + `advertise_ip` + `http_port`) and an
  `OnvifServer` wrapping `http.server` on a single listener, **path-routed**:
  `/onvif/device_service` and `/onvif/media_service`. Dispatch is by the SOAP
  **body's first child local-name** (version-independent); the response echoes
  the request's SOAP version + content-type. Unknown operations → a SOAP Fault
  with HTTP 500. All requests answered **HTTP 200** with valid SOAP (anonymous;
  any `wsse:Security` header is ignored).
- **`net.py` — `detect_lan_ip()`** using the UDP connect-trick (open a UDP
  socket, `connect(("8.8.8.8", 80))`, read `getsockname()[0]`) — returns the
  routing-interface IP reliably on multi-homed hosts (not hostname resolution).

### CLI `onvif_server.py`

```
onvif_server.py --stream-uri rtsp://<ip>:8554/evm [flags]
```
- `--stream-uri` (required): the RTSP URL to advertise.
- `--port` (default 8000): HTTP listener port for the SOAP services.
- `--advertise-ip` (default: `detect_lan_ip()`): IP embedded in XAddrs/stream URI host.
- Identity: `--manufacturer` (default "MotionAmplifier"), `--model` (default
  "EVM-Virtual"), `--serial` (default "evm-0001"), `--name` (default
  "EVM Magnified").
- `--no-discovery`: run only the HTTP SOAP server (manual-add-by-IP path).
- Disclaimer in epilog + on startup.

## ONVIF operation set (minimal Profile-S adoption set)

Shared constants (consistency is load-bearing — the profile token must round-trip):
- `PROFILE_TOKEN = "evm0"`, `VIDEO_SOURCE_TOKEN = "vs0"`,
  `VSC_TOKEN = "vsc0"` (VideoSourceConfiguration),
  `VEC_TOKEN = "vec0"` (VideoEncoderConfiguration).

XAddrs are built as `http://<advertise_ip>:<http_port>/onvif/<service>_service`.

**WS-Discovery:** respond to `Probe` with `ProbeMatch` (RelatesTo = Probe
MessageID; Types `dn:NetworkVideoTransmitter tds:Device`; XAddrs =
device_service URL; Scopes incl. `onvif://www.onvif.org/...`).

**Device service** (`/onvif/device_service`):
- `GetSystemDateAndTime` — current UTC + local (Protect often calls this first).
- `GetDeviceInformation` — Manufacturer/Model/FirmwareVersion/SerialNumber/HardwareId.
- `GetCapabilities` — includes a `<Media>` capability with the **media-service
  XAddr**, and a `<Device>` capability with the device XAddr.
- `GetServices` — Device + Media namespaces with their XAddrs (+ version).
- `GetScopes` — the device scopes.

**Media service** (`/onvif/media_service`):
- `GetProfiles` — one `Profile` token `PROFILE_TOKEN`, embedding a
  `VideoSourceConfiguration` (`VSC_TOKEN`) and `VideoEncoderConfiguration`
  (`VEC_TOKEN`, H264/H265, resolution, framerate, bitrate).
- `GetStreamUri` — **accepts the `ProfileToken` from the request**; returns a
  `MediaUri` with `Uri = stream_uri`, `InvalidAfterConnect=false`,
  `InvalidAfterReboot=false`, `Timeout=PT0S`. (If a token is supplied that
  doesn't match `PROFILE_TOKEN`, still return the stream URI — single-profile
  device — but the test exercises the matching-token round-trip.)
- `GetVideoSources` — one source (`VIDEO_SOURCE_TOKEN`).
- `GetVideoEncoderConfigurations` — the one `VEC_TOKEN` config.

(Operations Protect does not call return a SOAP Fault with HTTP 500 — valid
behavior; logged.)

## Data flow

1. Protect multicasts a WS-Discovery `Probe`. `WSDiscoveryResponder` replies with
   a `ProbeMatch` pointing at `http://<ip>:<port>/onvif/device_service`.
2. Protect POSTs SOAP to the device service: `GetSystemDateAndTime`,
   `GetDeviceInformation`, `GetCapabilities`/`GetServices` (learns the media XAddr).
3. Protect POSTs to the media service: `GetProfiles` (gets `PROFILE_TOKEN`),
   then `GetStreamUri` with that token → receives `stream_uri`.
4. Protect pulls the magnified stream from `stream_uri` (the RTSP-out server).

## Error handling

- Anonymous requests answered HTTP 200 with valid SOAP; a `wsse:Security` header,
  if present, is ignored (no auth in v1 — see Deferred).
- Malformed XML / unparseable body → SOAP Fault, HTTP 500.
- Unknown operation (no matching body local-name) → SOAP Fault, HTTP 500.
- HTTP listener bind failure (port in use) → clear error, non-zero exit at startup.
- The WS-Discovery responder runs in a daemon thread; failure to join the
  multicast group → warn and continue serving HTTP (manual-add still works).
- `detect_lan_ip()` failure (no route) → fall back to `127.0.0.1` with a warning;
  `--advertise-ip` overrides.

## Testing strategy

**Unit (x86):**
- Each `soap.py` builder: well-formed XML containing the right fields; e.g.
  `GetDeviceInformation` has the configured manufacturer/serial; `GetProfiles`
  contains `PROFILE_TOKEN`; `GetStreamUri` contains the `stream_uri` and the
  `InvalidAfterConnect=false` flags; envelope wrapper produces 1.1 vs 1.2
  correctly.
- `build_probe_match`: contains `RelatesTo` = the passed MessageID, Types
  `NetworkVideoTransmitter`, the device XAddr.
- SOAP body operation extraction: returns the right local-name for both 1.1 and
  1.2 envelopes; malformed body → None/fault.
- `detect_lan_ip()`: returns a non-loopback IPv4 string (or documented fallback).

**Integration (real, on x86 — localhost):**
- Start `OnvifServer` on `127.0.0.1:<ephemeral>`; POST real ONVIF SOAP envelopes
  (both a SOAP 1.1 and a SOAP 1.2 sample) via `urllib`:
  - `GetDeviceInformation` → 200, response has the configured identity.
  - `GetSystemDateAndTime` → 200, well-formed.
  - To the media path: `GetProfiles` → 200, **extract the profile token**, then
    `GetStreamUri` **with that token** → 200, response Uri == configured
    `stream_uri`. (This is the load-bearing token round-trip test.)
  - `GetCapabilities` → 200, the advertised Media XAddr path is
    `/onvif/media_service`.
  - An unknown operation → HTTP 500 SOAP Fault.
- Start `WSDiscoveryResponder` bound to a local socket; send a `Probe` datagram;
  assert a `ProbeMatch` is received echoing the Probe's MessageID and containing
  the device XAddr. (Localhost UDP; no multicast join required for the test —
  the responder accepts a unicast Probe too.)

**E2E (CLI, on x86):**
- Run `onvif_server.py --stream-uri rtsp://10.0.0.5:8554/evm --port <ephemeral>
  --no-discovery` as a subprocess; POST `GetStreamUri` and assert the configured
  URI; SIGTERM and confirm clean exit.

**Device/network-only (on-device checklist, README):**
- Real UniFi Protect on the LAN discovers and adopts the virtual camera; the
  magnified stream appears.
- **#1 risk — auth:** if Protect prompts for credentials, enter anything and
  verify the server still returns HTTP 200 (it ignores creds). If Protect
  *requires* valid WS-UsernameToken digest, adoption fails → add auth (see
  Deferred).
- Multicast discovery works on the real LAN (vs the manual-add fallback).
- `--advertise-ip` correctness on the multi-homed Jetson.

## Dependencies

None beyond the Python stdlib (`http.server`, `socketserver`, `socket`,
`xml.etree`, `urllib`, `uuid`, `datetime`, `threading`). No new pip/apt deps on
x86 or Jetson. (Runs anywhere Python 3.12 runs; it does not require the Jetson.)

## File structure

- `evm/onvif/__init__.py`
- `evm/onvif/soap.py` — pure builders + envelope wrapper + body-operation parser.
- `evm/onvif/discovery.py` — `build_probe_match` + `WSDiscoveryResponder`.
- `evm/onvif/net.py` — `detect_lan_ip`.
- `evm/onvif/server.py` — `OnvifDevice` dataclass, `OnvifServer`, request handler.
- `onvif_server.py` — CLI entry.
- `tests/test_onvif_soap.py`, `tests/test_onvif_discovery.py`,
  `tests/test_onvif_server.py` (HTTP integration), `tests/test_onvif_cli.py` (e2e),
  `tests/test_onvif_net.py`.
- `README.md` — ONVIF section + on-device/Protect checklist.

## Deferred (noted, not built here)

- **WS-UsernameToken authentication** — add if Protect requires credentials
  (the v1 server ignores any auth header and answers anonymously). This is the
  most likely on-device adoption gap.
- **Snapshot URI / `GetSnapshotUri`** — Protect can adopt without it; add if a
  thumbnail is desired.
- **PTZ / events / analytics services** — out of scope (a fixed virtual camera).
