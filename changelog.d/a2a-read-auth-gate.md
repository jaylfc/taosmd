### Fixed

- a2a read auth: in enforce mode, bus read routes need a verified token. A missing token is `401`, a token that fails verification or an agent without an `a2a_receive` grant is `403`, and a verified human assertion is accepted without a grant. Verify-and-warn mode and standalone servers are unchanged.
