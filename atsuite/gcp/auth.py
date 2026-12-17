"""Google-signed, audience-specific ID tokens for private Cloud Run services."""

import os
import re
from functools import lru_cache
from threading import Lock


@lru_cache(maxsize=128)
def cloud_run_auth(endpoint: str):
    if not re.fullmatch(r"https://[a-z0-9.-]+\.run\.app", endpoint):
        return None
    if not os.getenv("GCP_RUNTIME_SERVICE_ACCOUNT"):
        return None

    from google.auth.transport.requests import Request
    from google.oauth2.id_token import fetch_id_token_credentials

    transport = Request()
    credentials = fetch_id_token_credentials(endpoint, request=transport)
    lock = Lock()

    def authorize(request):
        with lock:
            credentials.before_request(transport, request.method, str(request.url), request.headers)
        return request

    return authorize
