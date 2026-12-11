"""Letting FNAS-LCD keep a user's ICICLE login while their training runs.

A training on Expanse can take several jobs, one after another, but the
login the ICICLE pod passes in lasts only a few hours. So when a user starts
a search, the site sends them to Tapis's login page as its own OAuth client
(settings.tapis_client_id), where they allow it to keep their login. Tapis
sends them back to CALLBACK with a one-time code, which the site trades for a
refresh token; user_tokens keeps that, in memory only, while the user has a
job in progress.
"""

from __future__ import annotations

import logging
from typing import Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import RedirectResponse

from ..config import settings
from ..deps import AuthRequired, get_session

router = APIRouter(prefix="/auth/tapis")
CALLBACK = "/auth/tapis/callback"


class _HideLoginCodes(logging.Filter):
    """Logs requests to CALLBACK without their query string: the one-time
    code Tapis sends there doesn't belong in the server's access log."""

    def filter(self, record: logging.LogRecord) -> bool:
        # uvicorn's access log arguments: client, method, path?query, ...
        args = record.args
        if isinstance(args, tuple) and len(args) > 2 and str(args[2]).startswith(CALLBACK + "?"):
            record.args = args[:2] + (CALLBACK,) + args[3:]
        return True


logging.getLogger("uvicorn.access").addFilter(_HideLoginCodes())


def _redirect_uri() -> str:
    # The callback URL registered on the site's client (tapis/register_client.py).
    return settings.public_url + CALLBACK


def _user(session: dict) -> str:
    if not session.get("tapis_username"):
        raise AuthRequired("Log in through the ICICLE portal first.")
    return session["tapis_username"]


@router.get("/login")
def login(session: dict = Depends(get_session)):
    """Send the user to Tapis's login page, to let the site keep their login."""
    _user(session)
    query = urlencode({"client_id": settings.tapis_client_id, "response_type": "code",
                       "redirect_uri": _redirect_uri()})
    return RedirectResponse(f"{settings.tapis_base_url}/v3/oauth2/authorize?{query}",
                            status_code=303)


@router.get("/callback")
def callback(code: Optional[str] = None, session: dict = Depends(get_session)):
    """Where Tapis's login page sends the user back, with a code if they
    allowed it. The login is kept only if it is theirs and they have a job
    in progress."""
    from ..services import tapis_service, user_tokens
    from ..services.job_manager import job_manager

    user = _user(session)
    if code:
        try:
            tokens = tapis_service.exchange_login_code(code, _redirect_uri())
            owner = tapis_service.get_userinfo(tokens["access_token"])
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, f"Couldn't keep your ICICLE login: {e}")
        if owner != user:
            raise HTTPException(403, "That ICICLE login is another user's.")
        if tokens["refresh_token"] and job_manager.has_jobs_in_progress(user):
            user_tokens.keep(user, tokens["refresh_token"], tokens["refresh_expires_in"])
    return RedirectResponse("/jobs", status_code=303)
