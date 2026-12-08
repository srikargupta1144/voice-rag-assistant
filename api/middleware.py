"""
File: api/middleware.py

Description:
    Request ids and access logging, and a guard for the routes that change documents.

Flow:
    every HTTP request
        -> RequestIdMiddleware.dispatch()
            -> request id = incoming X-Request-ID header or a new 12-hex id
            -> common.logging.request_id_var.set(id)   # all log lines in the request carry it
            -> call_next() -> response header X-Request-ID + one access log line
    POST /documents, DELETE /documents/{name}, POST /ingest
        -> DocumentGuardMiddleware.dispatch()     # before the request body is read
            -> another website's page (Origin of another host)  -> 403
            -> no admin token set and not from this computer    -> 403
            -> admin token set and X-Admin-Token missing/wrong  -> 401
            -> POST /documents without Content-Length / too big -> 411 / 413

Libraries used:
    logging - standard library; access logger "api.access"
    re - standard library; checks that an incoming request id is safe to reuse
    time - standard library; measures request duration
    uuid - standard library; generates new request ids
    starlette - third party; BaseHTTPMiddleware, Request and Response types
    hmac - standard library; constant-time comparison of the admin token
    ipaddress - standard library; checks for a loopback client address
    urllib.parse - standard library; reads the host of the Origin header
    starlette.responses - third party; JSONResponse for refused requests
    common.logging - project; request_id_var context variable for log lines

Created by: Srikar Gupta
Created date: 2026-11-18
Updated by: Srikar Gupta
Updated date: 2026-12-08

Change log:
    2026-11-18  Srikar Gupta  First version.
    2026-11-26  Srikar Gupta  File header and function comments in the standard format.
    2026-12-08  Srikar Gupta  DocumentGuardMiddleware: refuses document changes from other
                              websites, checks the admin token and the upload size before
                              the body is read.
    2026-12-08  Srikar Gupta  With no admin token set, document changes are accepted only
                              from this computer (loopback, no proxy headers); other
                              machines get 403 and are told to set a token.
"""

from __future__ import annotations

import hmac
import ipaddress
import logging
import re
import time
import uuid
from urllib.parse import urlsplit

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from common.logging import request_id_var

log = logging.getLogger("api.access")
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def new_request_id() -> str:
    """
    Function name: new_request_id
    Purpose: Create a new request id from the first 12 hex characters of a random UUID.
    Parameters:
        None
    Returns:
        str: A 12-character hexadecimal request id.
    """
    return uuid.uuid4().hex[:12]


class RequestIdMiddleware(BaseHTTPMiddleware):
    """
    Class name: RequestIdMiddleware
    Purpose: Gives every HTTP request an id, makes it available to all log lines, returns it
             in the X-Request-ID header and writes one access log line per request.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        """
        Function name: RequestIdMiddleware.dispatch
        Purpose: Reuse a safe incoming X-Request-ID header or create a new id, store it on
                 request.state and in request_id_var, call the next handler, then add the
                 X-Request-ID response header and log method, path, status and duration.
        Parameters:
            request (Request): The incoming HTTP request.
            call_next (Callable): Starlette callable that runs the rest of the application.
        Returns:
            Response: The response from the application with the X-Request-ID header added.
        """
        incoming = request.headers.get("x-request-id", "")
        rid = incoming if _SAFE_ID.match(incoming) else new_request_id()
        request.state.request_id = rid
        token = request_id_var.set(rid)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = rid
        log.info(
            "method=%s path=%s status=%s duration_ms=%.1f request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - start) * 1000,
            rid,
        )
        return response


UPLOAD_MARGIN_BYTES = 1024 * 1024  # form field names and multipart boundaries


def _is_change(method: str, path: str) -> bool:
    """
    Function name: _is_change
    Purpose: Tell whether a request changes the documents or the index.
    Parameters:
        method (str): HTTP method
        path (str): URL path
    Returns:
        bool: True for POST /documents, DELETE /documents/{name} and POST /ingest
    """
    path = path.rstrip("/")
    if method == "POST":
        return path in ("/documents", "/ingest")
    return method == "DELETE" and path.startswith("/documents/")


def _other_site(request: Request) -> bool:
    """
    Function name: _other_site
    Purpose: Tell whether the request was sent by a page of another website. Browsers send
             an Origin header with every POST and DELETE; a request with no Origin (a
             script, curl or a test client) is not from a web page. The page's own origin
             matches the Host (or X-Forwarded-Host behind a proxy); origins listed in
             api.cors_origins (other than "*") are also allowed.
    Parameters:
        request (Request): the incoming request
    Returns:
        bool: True when the request must be refused
    """
    origin = request.headers.get("origin")
    if not origin:
        return False
    host = urlsplit(origin).netloc.lower()
    own = {
        h.strip().lower()
        for h in (request.headers.get("host", ""), request.headers.get("x-forwarded-host", ""))
        if h.strip()
    }
    if host in own:
        return False
    allowed = request.app.state.services.settings.api.cors_origins
    return origin.rstrip("/") not in {o.rstrip("/") for o in allowed if o != "*"}


_PROXY_HEADERS = ("forwarded", "x-forwarded-for", "x-real-ip")


def _same_machine(request: Request) -> bool:
    """
    Function name: _same_machine
    Purpose: Tell whether the request comes from the computer the server runs on: the
             client address is a loopback address and no proxy header says it was passed
             on from somewhere else. Used to refuse changes from other machines when no
             admin token is set.
    Parameters:
        request (Request): the incoming request
    Returns:
        bool: True for a direct request from this computer
    """
    if any(request.headers.get(h) for h in _PROXY_HEADERS):
        return False
    host = request.client.host if request.client else ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class DocumentGuardMiddleware(BaseHTTPMiddleware):
    """
    Class name: DocumentGuardMiddleware
    Purpose: Checks every request that changes documents or the index before its body is
             read, so a refused upload is never received or stored: requests from other
             websites are refused (403), the admin token is checked when one is set (401),
             and an upload must state its size (411) and stay under the limit (413).
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        """
        Function name: DocumentGuardMiddleware.dispatch
        Purpose: Refuse the request with a JSON error, or pass it on unchanged.
        Parameters:
            request (Request): The incoming HTTP request.
            call_next (Callable): Starlette callable that runs the rest of the application.
        Returns:
            Response: the refusal, or the response of the application
        """
        if not _is_change(request.method, request.url.path):
            return await call_next(request)
        if _other_site(request):
            log.warning("refused change from another site origin=%s", request.headers["origin"])
            return JSONResponse({"detail": "Requests from other websites are not allowed."}, 403)
        api = request.app.state.services.settings.api
        token = api.admin_token.get_secret_value() if api.admin_token else ""
        if not token and not _same_machine(request):
            log.warning("refused change from another machine without an admin token")
            return JSONResponse(
                {
                    "detail": "Documents can only be changed from this computer. To allow "
                    "other machines, set VRA_API__ADMIN_TOKEN on the server and enter the "
                    "token on the page."
                },
                403,
            )
        given = request.headers.get("x-admin-token", "")
        if token and not hmac.compare_digest(given.encode("utf-8"), token.encode("utf-8")):
            return JSONResponse({"detail": "admin token required"}, 401)
        if request.method == "POST" and request.url.path.rstrip("/") == "/documents":
            length = request.headers.get("content-length")
            if length is None or not length.isdigit():
                return JSONResponse({"detail": "The upload must state its size."}, 411)
            cap = api.max_files_per_upload * api.max_document_mb * 1024 * 1024
            if int(length) > cap + UPLOAD_MARGIN_BYTES:
                return JSONResponse(
                    {
                        "detail": f"The upload is too large. Send at most "
                        f"{api.max_files_per_upload} files of up to {api.max_document_mb} MB."
                    },
                    413,
                )
        return await call_next(request)
