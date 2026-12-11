"""Each user's newest Tapis access token, and the logins users let the
service keep while their training runs, in memory only.

Every Tapis action is taken with the user's own login: the token the ICICLE
pod hands this service as a cookie on each page the user opens (see
deps.validate_tapis_token, which records it here). Work that outlives a page
request -- watching a training job, copying an upload to Expanse -- uses the
newest token seen for that user.

Those tokens last a few hours, but a training can take days, over several
Expanse jobs. So a user can let the service keep their login
(routers/auth.py): a refresh token of the service's own OAuth client, which
current() trades for a new access token when theirs has expired. It is kept
only while the user has a job in progress (job_manager forgets it once their
last one ends), and is forgotten if Tapis refuses to renew it. While Tapis
can't answer, e.g. in an outage, it is kept and tried again a few times, at
growing intervals (_RENEW_RETRY_MINUTES), before it is forgotten too.

Nothing is written to disk. When a user's token has expired, no login of
theirs is kept and they haven't opened a page since, that work waits
(wait_for) and carries on the next time they open FNAS-LCD. A restart
forgets every token and kept login, so work resumed after one waits the
same way.
"""

from __future__ import annotations

import base64
import json
import threading
import time
from typing import Optional

# A token this close to expiring isn't handed out: a call made with it could
# fail halfway, e.g. while waiting for Tapis to answer.
_MIN_REMAINING_SECONDS = 120
# When Tapis can't renew a kept login for now (e.g. in an outage), the minutes
# to wait before each next try: a few tries soon, then a couple much later.
# If the last one fails too, the login is forgotten.
_RENEW_RETRY_MINUTES = (5, 5, 5, 60, 60)

# username -> (token, expiry in epoch seconds)
_tokens: dict[str, tuple[str, float]] = {}
# username -> (refresh token, expiry, earliest next try, failed tries in a
# row), times in epoch seconds: the kept logins
_kept: dict[str, tuple[str, float, float, int]] = {}
_changed = threading.Condition()
# Renewing a kept login replaces its refresh token, so one renewal at a time.
_renewing = threading.Lock()


def token_claims(token: str) -> dict:
    """The claims inside a Tapis access token (a JWT), read without checking
    its signature: Tapis itself checks the token on every call. Empty if the
    token can't be read."""
    try:
        payload = token.split(".")[1]
        return json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except Exception:  # noqa: BLE001
        return {}


def remember(username: str, token: str, expires_at: Optional[float]) -> None:
    """Record a token Tapis has just confirmed belongs to `username`."""
    if not username or not token or expires_at is None:
        return
    with _changed:
        held = _tokens.get(username)
        if held is None or expires_at > held[1]:
            _tokens[username] = (token, expires_at)
            _changed.notify_all()


def keep(username: str, refresh_token: str, expires_in: Optional[float]) -> None:
    """Keep a login the user allowed the service to keep (routers/auth.py)."""
    expires_at = time.time() + expires_in if expires_in else float("inf")
    with _changed:
        _kept[username] = (refresh_token, expires_at, 0.0, 0)


def is_kept(username: Optional[str]) -> bool:
    with _changed:
        return bool(username) and username in _kept


def forget(username: str) -> None:
    with _changed:
        _kept.pop(username, None)


def current(username: Optional[str]) -> Optional[str]:
    """The user's newest token, if it is valid for a while yet, or else a
    new one from their kept login, if any."""
    if not username:
        return None
    return _valid(username) or _renew(username)


def _valid(username: str) -> Optional[str]:
    with _changed:
        held = _tokens.get(username)
    if held and held[1] - time.time() > _MIN_REMAINING_SECONDS:
        return held[0]
    return None


def _renew(username: str) -> Optional[str]:
    """A new token from the user's kept login. None if they have none, or if
    renewing it fails: if Tapis couldn't answer, it is tried again later, as
    _RENEW_RETRY_MINUTES says; otherwise it is forgotten."""
    with _renewing:
        token = _valid(username)  # renewed by another thread meanwhile?
        if token:
            return token
        with _changed:
            kept = _kept.get(username)
        if kept is None or time.time() < kept[2]:
            return None
        refresh_token, expires_at, _, failures = kept
        from . import tapis_service
        try:
            if expires_at <= time.time():
                raise RuntimeError("it has expired")
            new = tapis_service.renew_login(refresh_token)
        except Exception as e:  # noqa: BLE001
            temporary = tapis_service.is_temporary(e)
            if temporary and failures < len(_RENEW_RETRY_MINUTES):
                minutes = _RENEW_RETRY_MINUTES[failures]
                with _changed:
                    if _kept.get(username) == kept:  # not replaced meanwhile
                        _kept[username] = (refresh_token, expires_at, time.time() + 60 * minutes,
                                           failures + 1)
                print(f"Couldn't renew the kept ICICLE login of {username} for now ({e}); "
                      f"trying again in {minutes} minutes", flush=True)
                return None
            forget(username)
            tries = f"; tried {failures + 1} times" if temporary else ""
            print(f"Couldn't renew the kept ICICLE login of {username} ({e}{tries}); "
                  "their jobs wait for their next visit", flush=True)
            return None
        token = new["access_token"]
        remember(username, token, token_claims(token).get("exp"))
        if new["refresh_token"]:
            keep(username, new["refresh_token"], new["refresh_expires_in"])
        return token


def wait_for(username: Optional[str], stop: Optional[threading.Event] = None) -> Optional[str]:
    """Return a valid token for the user, waiting until they open a page if
    theirs has expired and no login of theirs is kept. Returns None if `stop`
    is set first, or if there is no user to wait for."""
    if not username:
        return None
    while True:
        token = current(username)
        if token:
            return token
        if stop is not None and stop.is_set():
            return None
        with _changed:
            # Woken by remember(); the timeout re-checks `stop` now and then.
            _changed.wait(timeout=5)
