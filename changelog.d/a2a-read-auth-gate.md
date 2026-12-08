### Fixed

- a2a read auth: bus read routes (`GET /a2a/...`, including the stream) now need a verified registry token when a registry verifier is configured. In enforce mode a missing token is `401`, a token that fails verification or an agent without an `a2a_receive` grant is `403`, and a verified human assertion is accepted without a grant.
- Behaviour change in verify-and-warn mode (the default): a presented token that fails verification (forged, expired, revoked, wrong issuer, or the registry key or revocation feed has not loaded) is now refused on bus reads, `403` or `401` for a failed human assertion, instead of getting a filtered read. This matches the send path. A missing token is still logged and allowed, and so is a verified agent without a grant. A grant lookup that cannot be completed is refused for a presented token.
- A Bearer equal to the configured `server_token` is not a registry token: it counts as a missing token, so reads stay open in verify-and-warn mode and are `401` in enforce mode.
- Servers with no registry verifier are unchanged.
