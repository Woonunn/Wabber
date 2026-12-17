"""Attach Alibaba FC HTTP trigger signatures to a single experiment endpoint."""

import os
from datetime import UTC, datetime
from urllib.parse import urlsplit, parse_qsl
from alibabacloud_openapi_util.client import Client
from Tea.request import TeaRequest


def bind(runtime, target, uid, provider):
    endpoint = urlsplit(target.endpoint)
    if endpoint.scheme != "https" or not endpoint.hostname.endswith(".fcapp.run"):
        raise ValueError("Unexpected FC endpoint")

    def auth(request):
        url = urlsplit(str(request.url))
        if (url.scheme, url.netloc) != (endpoint.scheme, endpoint.netloc):
            raise ValueError("Unexpected FC signing destination")
        headers = {"x-acs-date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
        token = os.getenv("ALIBABA_CLOUD_SECURITY_TOKEN")
        if token:
            headers["x-acs-security-token"] = token
        req = TeaRequest()
        req.method = request.method
        req.pathname = url.path
        req.headers = headers
        req.query = dict(parse_qsl(url.query))
        authorization = Client.get_authorization(
            req,
            "ACS3-HMAC-SHA256",
            "",
            os.environ["ALIBABA_CLOUD_ACCESS_KEY_ID"],
            os.environ["ALIBABA_CLOUD_ACCESS_KEY_SECRET"],
        )
        request.headers.update({**headers, "Authorization": authorization})
        return request

    if provider == "ali_fc":
        runtime._client(target).session.auth = auth
    else:
        runtime._client(target, uid)._http_client.auth = auth
