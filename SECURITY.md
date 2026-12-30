# Security policy

Please report suspected security issues privately. On the
[repository Security tab](https://github.com/SourceHat/AmpWeave/security),
use **Report a vulnerability** if available. If private reporting is not
available, open a public issue titled **Request for a private reporting
channel** with no technical details. Wait for a maintainer to arrange a
private channel before sharing your report.

In private, include the affected tag or commit, platform, impact, and a
minimal reproducer using synthetic data. Remove credentials, real prompts,
model weights and private host information. Fixes target the latest stable
release and `main`; older versions have no guaranteed backport schedule.

## Running the server

Bind to loopback unless remote access is intentional. Use
`AMPWEAVE_API_TOKEN` for remote clients and terminate TLS at a trusted
proxy. Keep the model directory read-only and load only checkpoints and
native dependencies whose origin you trust. Never include request headers,
tokens or private model data in public bug reports.
