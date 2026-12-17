"""Stage a checksum-sealed, workload-specific overlay in private OSS for the existing FC base image."""

import hashlib
import io
import json
import os
import tarfile
from dotenv import load_dotenv
from experiments.e3.cloud_v5 import OUT, ROOT, read, write
from experiments.e3.cloud_v5_deploy import SHORT, create_ali

BASE_IMAGE = "woonunn/atsuite:e3-retail-4359fdd5e1cba514"
BOOT = """import hashlib,io,os,runpy,sys,tarfile
from pathlib import Path
import alibabacloud_oss_v2 as oss
cfg=oss.config.load_default()
cfg.region="us-east-1"
cfg.use_internal_endpoint=True
cfg.credentials_provider=oss.credentials.EnvironmentVariableCredentialsProvider()
data=oss.Client(cfg).get_object(oss.GetObjectRequest(bucket="wabber",key=os.environ["E3_BUNDLE_KEY"])).body.read()
assert hashlib.sha256(data).hexdigest()==os.environ["E3_BUNDLE_SHA"]
dest=Path("/tmp/wabber-v5-bundle");dest.mkdir(exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(data),mode="r:gz") as tar:tar.extractall(dest,filter="data")
sys.path[:0]=[str(dest),str(dest/"deps")]
os.environ["E3_REPLAY_PAYLOAD"]=str(dest/"payload")
os.umask(0o022)
runpy.run_module("atsuite_sdk.mcp_server" if os.environ["ATSUITE_RUNTIME"]=="mcp" else "atsuite_sdk.function",run_name="__main__")
"""


def bundles():
    import alibabacloud_oss_v2 as oss
    from atsuite.ali.oss import AliOSS

    client = AliOSS("wabber").client
    context = OUT / "context"
    data = context / "payload"
    tasks = read(data / "tasks.json")
    result = {}
    for w in SHORT:
        path = OUT / ("bundle-" + SHORT[w] + ".tgz")
        specs = {k: v for k, v in tasks.items() if v["workload"] == w}
        with tarfile.open(path, "w:gz", compresslevel=1, dereference=True) as tar:
            seen = set()

            def put(f, arc):
                if arc not in seen:
                    tar.add(f, arc)
                    seen.add(arc)

            for n in ("cloud_v5_extra.py", "cloud_replay_tools.py"):
                put(context / n, n)
            raw = json.dumps(specs).encode()
            info = tarfile.TarInfo("payload/tasks.json")
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
            for k, s in specs.items():
                if w == "Filesystem":
                    blobs = s["fixture"].values()
                elif w == "AgentBenchDB":
                    blobs = [s["fixture"]]
                else:
                    blobs = []
                for sha in blobs:
                    put(data / "blobs" / sha, "payload/blobs/" + sha)
                if w == "ScientificComputation":
                    name = s["initial_state"]["file"]
                    put(data / "scientific" / name, "payload/scientific/" + name)
                    put(
                        data / "solutions" / (k + ".npz"),
                        "payload/solutions/" + k + ".npz",
                    )
            if w == "BabyAI":
                put(context / "amd64", "deps")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        key = f"cloud-replay-v5/assets/{sha}.tgz"
        with path.open("rb") as stream:
            client.put_object(
                oss.PutObjectRequest(
                    bucket="wabber", key=key, body=stream, acl="private"
                )
            )
        result[w] = {"key": key, "sha": sha, "bytes": path.stat().st_size}
        print("private overlay", w, path.stat().st_size, flush=True)
    write(OUT / "ali-bundles.json", result)


def main():
    load_dotenv(ROOT / ".env")
    from atsuite.ali.ali import Ali
    from atsuite.ali.sls import AliSLS
    from concurrent.futures import ThreadPoolExecutor

    if not (OUT / "ali-bundles.json").is_file():
        bundles()
    bundle = read(OUT / "ali-bundles.json")
    client = Ali().get_fc_client()
    sls = AliSLS(
        os.environ["ATSUITE_ALI_SLS_PROJECT"], os.environ["ATSUITE_ALI_SLS_LOCATION"]
    )

    def go(pair):
        w, p = pair
        try:
            create_ali(w, p, BASE_IMAGE, client, sls, overlay=(bundle[w], BOOT))
        except Exception as e:
            import re

            print(
                "function setup",
                w,
                p,
                type(e).__name__,
                getattr(e, "code", ""),
                re.sub(
                    r"[A-Za-z0-9+/=_-]{40,}",
                    "<omitted>",
                    str(getattr(e, "message", "")).split("request id:")[0],
                )[:170],
                flush=True,
            )

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(go, [(w, p) for w in SHORT for p in ("ali_fc", "ali_agentrun")]))


if __name__ == "__main__":
    main()
