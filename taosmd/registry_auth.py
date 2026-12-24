"""Registry-based authentication for the A2A bus (opt-in).

When a taOS agent registry is configured, a sender on the bus must present an
EdDSA-JWT minted by that registry. The token is verified against the registry's
Ed25519 public key, and the policy layer additionally requires that the token's
``sub`` (the agent's canonical_id) matches the message ``from`` and is not in the
registry's revocation list.

With no registry configured the bus keeps its free-handle behaviour, so a
standalone install is unaffected. The crypto stack (``pyjwt`` + ``cryptography``)
is an optional extra; if a registry is configured but the libraries are missing,
verification raises :class:`AuthError` with an actionable message rather than
silently trusting the handle.
"""
from __future__ import annotations

import json
import logging
import math
import unicodedata
import time
import urllib.request

logger = logging.getLogger(__name__)

# Registry endpoints, relative to the configured base URL (taOS contract).
PUBKEY_PATH = "/api/agents/registry/pubkey"
REVOKED_PATH = "/api/agents/registry/revoked"
GRANTS_PATH = "/api/agents/registry/grants"

# The literal ``iss`` the taOS registry mints into every token (#159). The bus
# pins this so a token from any other issuer is rejected.
REGISTRY_ISS = "taos-registry"


class AuthError(Exception):
    """Raised when a token fails verification or the auth policy."""


class HumanAuthError(AuthError):
    """Raised when a human principal's sub does not match the claimed from."""


class HumanAssertionError(AuthError):
    """Raised when a human assertion is missing, malformed, over-long, for
    another bus or from an untrusted issuer. The bus answers 401."""


# Human assertions skip the grants check and the revocation feed, so the bus
# bounds how long one can live and which bus it is for.
HUMAN_ASSERTION_MAX_LIFETIME = 900
# Allowed clock difference between the minting host and this bus. The bus does
# the iat/exp/nbf checks itself rather than relying on the JWT library.
HUMAN_ASSERTION_LEEWAY = 60
HUMAN_SUB_PREFIX = "human:"


def is_human_lookalike(value) -> bool:
    """True for a value that reads as ``human:...`` after NFKC + casefold but is
    not spelled exactly with the ``human:`` prefix (``HUMAN:jay``, full-width
    forms). The bus refuses these instead of treating them as ordinary ids."""
    if not isinstance(value, str) or value.startswith(HUMAN_SUB_PREFIX):
        return False
    return unicodedata.normalize("NFKC", value).casefold().startswith(HUMAN_SUB_PREFIX)


def _require_jwt():
    try:
        import jwt  # noqa: PLC0415
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (  # noqa: PLC0415
            Ed25519PublicKey,  # noqa: F401
        )
    except ImportError as exc:  # pragma: no cover - exercised via degrade test
        raise AuthError(
            "registry auth requires the crypto extra: pip install taosmd[registry]"
        ) from exc
    return jwt


def decode_and_verify(token: str, public_key: str, *, verify_aud: bool = True,
                      verify_time: bool = True) -> dict:
    """Verify an EdDSA JWT against an Ed25519 public key and return its claims.

    Raises :class:`AuthError` on a bad signature, malformed token, or expiry.
    ``verify_aud=False`` leaves the audience for the caller to check (human
    assertions carry the bus id as ``aud``); ``verify_time=False`` likewise
    leaves ``exp``/``iat``/``nbf`` to the caller (human assertions get an
    explicit leeway).
    """
    jwt = _require_jwt()
    try:
        return jwt.decode(
            token, public_key, algorithms=["EdDSA"],
            options={
                "verify_aud": verify_aud,
                "verify_exp": verify_time,
                "verify_iat": verify_time,
                "verify_nbf": verify_time,
            },
        )
    except Exception as exc:  # noqa: BLE001 - normalise to AuthError
        raise AuthError(f"token verification failed: {exc}") from exc


def _finite_number(value) -> bool:
    """A real, finite number: not a bool, string, NaN or Infinity."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        # An int too large for a float (e.g. 10**400) is not a usable time.
        return False


def _check_human_assertion(claims: dict, claimed_from: str, *, expected_iss,
                           human_principal_ids, bus_id, now: float) -> None:
    """Validate a verified token as a human assertion or raise.

    Everything here is :class:`HumanAssertionError` (401) except a sub/from
    mismatch, which is :class:`HumanAuthError` (403).
    """
    sub = claims.get("sub")
    if claims.get("principal_type") != "human":
        raise HumanAssertionError(
            f"{sub!r} is a human principal id and needs a human assertion"
        )
    # The claim only counts from the trusted issuer, whatever the verifier pins.
    if claims.get("iss") != REGISTRY_ISS or (expected_iss and claims.get("iss") != expected_iss):
        raise HumanAssertionError("human assertion is not from the trusted issuer")
    static = human_principal_ids or set()
    if not (
        (isinstance(sub, str) and sub.startswith(HUMAN_SUB_PREFIX) and len(sub) > len(HUMAN_SUB_PREFIX))
        or sub in static
    ):
        raise HumanAssertionError(f"human sub must be spelled 'human:<user_id>', got {sub!r}")
    exp, iat = claims.get("exp"), claims.get("iat")
    if not (_finite_number(exp) and _finite_number(iat)):
        raise HumanAssertionError("human assertion requires finite numeric exp and iat")
    if "aud" not in claims:
        raise HumanAssertionError("human assertion requires aud")
    if exp - iat > HUMAN_ASSERTION_MAX_LIFETIME or exp <= iat:
        raise HumanAssertionError(
            f"human assertion lifetime must be at most {HUMAN_ASSERTION_MAX_LIFETIME}s"
        )
    if iat > now + HUMAN_ASSERTION_LEEWAY:
        raise HumanAssertionError("human assertion is issued in the future")
    if exp <= now - HUMAN_ASSERTION_LEEWAY:
        raise HumanAssertionError("human assertion has expired")
    nbf = claims.get("nbf")
    if nbf is not None:
        if not _finite_number(nbf):
            raise HumanAssertionError("human assertion nbf must be a finite number")
        if nbf > now + HUMAN_ASSERTION_LEEWAY:
            raise HumanAssertionError("human assertion is not valid yet")
    if not bus_id:
        raise HumanAssertionError("bus id is not configured; refusing human assertions")
    aud = claims.get("aud")
    if aud != bus_id and aud != [bus_id]:
        raise HumanAssertionError("human assertion audience is not this bus")
    if sub != claimed_from:
        logger.warning("human principal %r sub/from mismatch: sub=%r, from=%r",
                       sub, sub, claimed_from)
        raise HumanAuthError(
            f"human token sub {sub!r} does not match from {claimed_from!r}"
        )


def authorize_sender(token: str, claimed_from: str, *, public_key: str,
                     revoked, expected_iss: str | None = None,
                     human_principal_ids: set[str] | None = None,
                     bus_id: str | None = None, clock=time.time) -> dict:
    """Authorise a bus sender. Returns the verified claims or raise AuthError.

    Policy (after the EdDSA signature check):
      * the token must carry a ``sub`` (the principal canonical_id);
      * a token with ``principal_type="human"`` from the trusted issuer is a
        human assertion (see :func:`_check_human_assertion`): ``human:<id>``
        sub, ``from == sub``, ``exp``/``iat``/``aud`` required, lifetime at most
        900 s, ``aud`` equal to ``bus_id``. Humans skip the revocation set;
      * an id in ``human_principal_ids`` is also human and needs the same
        assertion; a ``human:``-prefixed id never passes as an agent;
      * for agent principals, ``sub`` must equal ``from`` and not be revoked;
      * when ``expected_iss`` is set, ``iss`` must match it (issuer pinning).

    ``revoked`` is a set or a zero-argument callable returning one; it is read
    only for agents.
    """
    static = human_principal_ids or set()
    # Signature only here: human assertions are time-checked explicitly (with a
    # leeway) below, and agent tokens are re-decoded strictly further down.
    raw = decode_and_verify(token, public_key, verify_aud=False, verify_time=False)
    sub = raw.get("sub")
    if not sub:
        raise AuthError("token has no 'sub' (canonical_id) claim")
    if is_human_lookalike(sub):
        raise AuthError(f"token sub {sub!r} imitates a human principal id")
    claim_human = raw.get("principal_type") == "human"
    human_from = isinstance(claimed_from, str) and (
        claimed_from.startswith(HUMAN_SUB_PREFIX) or claimed_from in static
    )
    human_sub = isinstance(sub, str) and (sub.startswith(HUMAN_SUB_PREFIX) or sub in static)
    if claim_human or human_sub or human_from:
        if claim_human or human_sub:
            _check_human_assertion(
                raw, claimed_from, expected_iss=expected_iss,
                human_principal_ids=static, bus_id=bus_id, now=clock(),
            )
            return raw
        # An agent token naming a human as the sender.
        raise HumanAuthError(
            f"token sub {sub!r} cannot speak as human principal {claimed_from!r}"
        )
    claims = decode_and_verify(token, public_key)
    if sub != claimed_from:
        raise AuthError(f"token sub {sub!r} does not match from {claimed_from!r}")
    revoked_set = revoked() if callable(revoked) else revoked
    if sub in revoked_set:
        raise AuthError(f"canonical_id {sub!r} is revoked")
    if expected_iss is not None and claims.get("iss") != expected_iss:
        raise AuthError(f"token iss {claims.get('iss')!r} != expected {expected_iss!r}")
    return claims


def claims_are_human(claims: dict) -> bool:
    """True for claims :func:`authorize_sender` accepted as a human assertion."""
    return claims.get("principal_type") == "human" and claims.get("iss") == REGISTRY_ISS


class RegistryVerifier:
    """Caching wrapper that authorises bus senders against a taOS registry.

    The Ed25519 public key is fetched once and cached (it rotates rarely). The
    revocation set is fetched and re-fetched on ``refresh_interval`` so revokes
    propagate without a restart, matching the registry poll-and-cache model.

    Revocation failures are handled fail-closed where it matters: if the feed
    has NEVER loaded, :meth:`authorize` raises (we cannot prove an agent is
    unrevoked, so we refuse). Once a known-good set is cached, a later refresh
    failure keeps that set (a transient outage must not silently un-revoke an
    agent, nor take the whole bus down).

    ``pubkey_loader`` and ``revoked_loader`` are injected so the network layer
    can be supplied by the caller (and stubbed in tests). ``clock`` defaults to
    wall-clock ``time.time``; an injected clock makes refresh timing testable.

    ``human_principal_ids`` is the set of canonical_ids that belong to human
    principals (controller sessions). Human principals skip the registry
    revocation check (they are not in the registry) and skip the grants check.
    A human principal whose token ``sub`` does not match the message ``from``
    raises :class:`HumanAuthError`, which the bus always rejects (even in
    verify-and-warn mode) so a human cannot impersonate another human or an
    agent handle.
    """

    def __init__(self, *, pubkey_loader, revoked_loader,
                 refresh_interval: float = 300.0, clock=time.time,
                 expected_iss: str | None = None,
                 human_principal_ids: set[str] | None = None,
                 staleness_bound: float | None = None,
                 bus_id: str | None = None):
        self._bus_id = bus_id
        self._pubkey_loader = pubkey_loader
        self._revoked_loader = revoked_loader
        self._refresh_interval = refresh_interval
        self._clock = clock
        self._expected_iss = expected_iss
        self._human_principal_ids = human_principal_ids or set()
        self._staleness_bound = (
            staleness_bound if staleness_bound is not None
            else 6 * refresh_interval
        )
        logger.info("resolved human principal set: %s",
                    sorted(self._human_principal_ids))
        self._pubkey: str | None = None
        self._revoked: set[str] = set()
        self._revoked_fetched_at: float | None = None

    def is_human(self, canonical_id: str) -> bool:
        """Return True if ``canonical_id`` is a known human principal."""
        return canonical_id in self._human_principal_ids

    def _get_pubkey(self) -> str:
        if self._pubkey is None:
            self._pubkey = self._pubkey_loader()
        return self._pubkey

    def public_key(self) -> str:
        """The registry's Ed25519 public key (PEM), fetched once and cached."""
        return self._get_pubkey()

    @property
    def bus_id(self) -> str | None:
        """The id of this bus, which signed statements must name as ``aud``."""
        return self._bus_id

    def _get_revoked(self) -> set[str]:
        now = self._clock()
        cache_age = (float("inf") if self._revoked_fetched_at is None
                     else now - self._revoked_fetched_at)
        stale = (cache_age >= self._refresh_interval
                 or cache_age > self._staleness_bound)
        if stale:
            try:
                self._revoked = set(self._revoked_loader())
                self._revoked_fetched_at = now
            except Exception as exc:  # noqa: BLE001
                if self._revoked_fetched_at is None:
                    raise AuthError(
                        f"revocation feed unavailable, refusing to authorise: {exc}"
                    ) from exc
                if cache_age > self._staleness_bound:
                    raise AuthError(
                        f"revocation set stale ({cache_age:.0f}s > "
                        f"{self._staleness_bound:.0f}s), "
                        f"refusing to authorise: {exc}"
                    ) from exc
                logger.warning("registry revocation refresh failed, "
                               "using last-good set: %s", exc)
        return self._revoked

    def authorize(self, token: str, claimed_from: str) -> dict:
        """Authorise a sender; return verified claims or raise AuthError.

        Human assertions never touch the revocation feed (so a registry outage
        cannot lock out a controller session); the feed is fetched lazily and
        only for agents, after the claims are verified.
        """
        return authorize_sender(
            token, claimed_from,
            public_key=self._get_pubkey(), revoked=self._get_revoked,
            expected_iss=self._expected_iss,
            human_principal_ids=self._human_principal_ids,
            bus_id=self._bus_id, clock=self._clock,
        )


# --- response parsers --------------------------------------------------------
# The registry's exact JSON shape is not pinned in the contract yet, so accept
# the common ones: a raw PEM body, or a JSON object carrying the key under a
# conventional field. The revoked feed is the agreed [{canonical_id,...}] list
# (also tolerate a {"revoked": [...]} wrapper).

def parse_pubkey_response(body: str) -> str:
    """Extract an Ed25519 public key (PEM) from a registry response body."""
    text = body.strip()
    if text.startswith("-----BEGIN"):
        return body
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AuthError(f"unrecognised pubkey response: {exc}") from exc
    if isinstance(obj, dict):
        for field in ("pubkey", "public_key", "publicKey", "key"):
            val = obj.get(field)
            if isinstance(val, str) and val.strip():
                return val
    raise AuthError("pubkey response had no recognised key field")


def parse_revoked_response(body: str) -> set[str]:
    """Extract the set of revoked canonical_ids from a revoked-feed body."""
    obj = json.loads(body)
    if isinstance(obj, dict):
        obj = obj.get("revoked", [])
    revoked: set[str] = set()
    for rec in obj or []:
        if isinstance(rec, str):
            revoked.add(rec)
        elif isinstance(rec, dict):
            cid = rec.get("canonical_id") or rec.get("sub") or rec.get("id")
            if isinstance(cid, str) and cid:
                revoked.add(cid)
    return revoked


def _http_get(url: str, timeout: float = 5.0, token: str | None = None) -> str:
    """GET ``url`` and return the body text.

    When ``token`` is given it is sent as ``Authorization: Bearer <token>``.
    The pubkey endpoint is public (no token); only the auth-gated revoked feed
    passes one (the #710 contract).
    """
    req = urllib.request.Request(url)  # noqa: S310
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return resp.read().decode("utf-8")


def _parse_expires_at(value) -> float | None:
    """Normalise a grant ``expires_at`` to epoch seconds.

    Accepts epoch ints/floats (and numeric strings) plus ISO-8601 strings,
    which is what the taOS registry feed actually sends (e.g.
    ``2026-06-12T00:00:00+00:00``). Naive ISO datetimes are read as UTC.
    Returns None when the value cannot be parsed (caller fails closed).
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        from datetime import datetime, timezone  # noqa: PLC0415
        s = value.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    return None


def parse_grants_response(body: str) -> list[dict]:
    """Extract grant records from a registry grants-feed response body.

    Returns the raw list of grant dicts; callers filter by expires_at.
    Each record is expected to carry at least ``canonical_id``.  The
    ``project_id`` field is preserved when present; rows that omit it are
    treated as global grants (``project_id`` defaults to ``None``).
    """
    obj = json.loads(body)
    if isinstance(obj, dict):
        obj = obj.get("grants", [])
    return [r for r in (obj or []) if isinstance(r, dict) and r.get("canonical_id")]


class GrantsVerifier:
    """Caching wrapper that checks whether an agent has an active permission grant.

    Polls ``GET /api/agents/registry/grants`` (admin-only) on interval and
    caches the result. The bus enforcement gate requires *both* a valid JWT
    (RegistryVerifier) *and* an active grant (this class).

    Fail semantics mirror RegistryVerifier: if the feed has NEVER loaded,
    :meth:`has_grant` raises AuthError (fail-closed — cannot prove a grant
    exists). Once a known-good list is cached, a transient refresh failure
    keeps the last-good set rather than silently removing all grants.

    Phase 1 (initial deploy): ``expires_at`` is always null, so every record
    in the feed counts as active. Phase 2 adds real expiries.
    """

    def __init__(self, *, grants_loader, refresh_interval: float = 300.0,
                 clock=time.time):
        self._grants_loader = grants_loader
        self._refresh_interval = refresh_interval
        self._clock = clock
        self._grants: list[dict] = []
        self._fetched_at: float | None = None

    def _get_grants(self) -> list[dict]:
        now = self._clock()
        stale = (self._fetched_at is None
                 or now - self._fetched_at >= self._refresh_interval)
        if stale:
            try:
                self._grants = self._grants_loader()
                self._fetched_at = now
            except Exception as exc:  # noqa: BLE001
                if self._fetched_at is None:
                    raise AuthError(
                        f"grants feed unavailable, refusing to authorise: {exc}"
                    ) from exc
                logger.warning("grants feed refresh failed, using last-good set: %s", exc)
        return self._grants

    def has_grant(self, canonical_id: str, scope: str | None = None,
                  project_id: str | None = None) -> bool:
        """Return True if the agent has at least one active (unexpired) grant.

        When ``scope`` is given, at least one grant must match that scope.
        When ``scope`` is ``None``, any active grant for the agent suffices.

        When ``project_id`` is given, at least one matching grant must either
        carry the same ``project_id`` OR carry ``None`` for ``project_id``
        (a global grant that matches any project).  When ``project_id`` is
        ``None``, the project dimension is not checked (any grant passes).

        Raises :class:`AuthError` if the feed has never been loaded.
        """
        now = self._clock()
        grants = self._get_grants()
        for g in grants:
            if g.get("canonical_id") != canonical_id:
                continue
            exp = g.get("expires_at")
            if exp is not None:
                exp = _parse_expires_at(exp)
                if exp is None:
                    # Un-parseable expiry: treat the grant as expired (fail
                    # closed) rather than raising TypeError into a 500.
                    logger.warning("grant for %r has unparseable expires_at %r; treating as expired", canonical_id, g.get("expires_at"))
                    continue
                if exp < now:
                    continue
            if scope is not None and g.get("scope") != scope:
                continue
            # Project-scoped grant matching:
            #   - project_id param is None  -> skip project check entirely
            #   - row project_id is None    -> global grant, matches any project
            #   - otherwise row must match the param exactly
            if project_id is not None:
                row_proj = g.get("project_id")
                if row_proj is not None and row_proj != project_id:
                    continue
            return True
        return False


def grants_verifier_from_url(base_url: str, *, refresh_interval: float = 300.0,
                              opener=_http_get, clock=time.time,
                              grants_token: str | None = None) -> "GrantsVerifier":
    """Build a :class:`GrantsVerifier` that fetches from a registry base URL."""
    base = base_url.rstrip("/")
    return GrantsVerifier(
        grants_loader=lambda: parse_grants_response(
            opener(base + GRANTS_PATH, token=grants_token)),
        refresh_interval=refresh_interval, clock=clock,
    )


def verifier_from_url(base_url: str, *, refresh_interval: float = 300.0,
                      opener=_http_get, clock=time.time,
                      expected_iss: str | None = REGISTRY_ISS,
                      revoked_token: str | None = None,
                      human_principal_ids: set[str] | None = None,
                      staleness_bound: float | None = None,
                      bus_id: str | None = None) -> "RegistryVerifier":
    """Build a :class:`RegistryVerifier` that fetches from a registry base URL.

    The HTTP getter is injectable (``opener``) so callers/tests can supply
    their own transport. Standalone code never calls this (no registry URL).

    ``revoked_token`` is the taOS local/admin token sent as a Bearer header on
    the revoked-feed poll (the #710 contract moved it behind admin auth). The
    pubkey endpoint stays public and is fetched without a token.

    ``human_principal_ids`` is the set of canonical_ids that belong to human
    principals (controller sessions). These principals skip the registry
    revocation check and their sub/from mismatch is always rejected.

    ``staleness_bound`` is the maximum age (in seconds) of a cached revocation
    set before a refresh failure fails closed instead of tolerating. When
    ``None`` it defaults to ``6 * refresh_interval``.
    """
    base = base_url.rstrip("/")
    return RegistryVerifier(
        pubkey_loader=lambda: parse_pubkey_response(opener(base + PUBKEY_PATH)),
        revoked_loader=lambda: parse_revoked_response(
            opener(base + REVOKED_PATH, token=revoked_token)),
        refresh_interval=refresh_interval, clock=clock, expected_iss=expected_iss,
        human_principal_ids=human_principal_ids,
        staleness_bound=staleness_bound, bus_id=bus_id,
    )
