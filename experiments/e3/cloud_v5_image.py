"""Assemble immutable, deduplicated v5 inputs and push private, architecture-specific runtime images."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile
import base64

import boto3
import numpy as np
from dotenv import load_dotenv
from experiments.e3.cloud_v5 import OUT, ROOT, prepare, read, write
from experiments.e3.manifest import digest
from experiments.e3.review_scientific_answers import reported_tensor

CONTEXT = OUT / "context"
BASES = {
    "aws_lambda": "e3codex-aws-20261110-aws_lambda:latest",
    "aws_agentcore": "e3codex-aws-20261110-aws_agentcore:latest",
}


def stage():
    data = CONTEXT / "payload"
    data.mkdir(parents=True, exist_ok=True)
    for n in ("blobs", "scientific", "solutions"):
        (data / n).mkdir(exist_ok=True)

    def blob(src, sha):
        if digest(src) != sha:
            raise ValueError(str(src))
        dest = data / "blobs" / sha
        if not dest.exists():
            os.link(src, dest)

    tasks = {}
    for r in prepare():
        if r["cohort"] != "expanded":
            continue
        d = Path(r["directory"])
        spec = read(d / "replay.json")
        g = read(d / "trace.atg.json")
        defn = spec["definition"]
        w = r["workload"]
        s = {"task": r["task"], "workload": w, "expansion": True}
        if w == "Filesystem":
            s.update(fixture=defn["input_sha256"], reference=read(d / "reference.json"))
            for f, sha in s["fixture"].items():
                blob(d / "inputs" / f, sha)
        elif w == "AgentBenchDB":
            sha = defn["database_sha256"]
            blob(d / defn["database"], sha)
            s["fixture"] = sha
        elif w == "ScientificComputation":
            src = next((d / "inputs").glob("*.npz"))
            if not (data / "scientific" / src.name).exists():
                os.link(src, data / "scientific" / src.name)
            with np.load(src) as x:
                np.savez(
                    data / "solutions" / (r["key"] + ".npz"),
                    solution=np.linalg.solve(x["A"], x["B"]),
                )
            s.update(
                initial_state={"file": src.name},
                solution_tensor=reported_tensor(g["nodes"][-1]["output"]),
            )
        else:
            s.update(env=defn["env"], seed=defn["seed"])
        tasks[r["key"]] = s
    write(data / "tasks.json", tasks)
    for file in ("cloud_v5_extra.py", "cloud_replay_tools.py"):
        shutil.copyfile(ROOT / "experiments/e3" / file, CONTEXT / file)
    # Use the same wheels as capture for AMD64, with the matching native pygame wheel for ARM.
    deps = ROOT / "results/e3-expansion-sources/babyai-deps"
    for arch in ["amd64", "arm64"]:
        target = CONTEXT / arch
        target.mkdir(exist_ok=True)
        packages = ["minigrid", "gymnasium", "farama_notifications", "cloudpickle"]
        if arch == "amd64":
            packages.extend(["pygame", "pygame.libs"])
        for n in packages:
            if not (target / n).exists():
                shutil.copytree(
                    deps / n, target / n, ignore=shutil.ignore_patterns("__pycache__")
                )
        if arch == "arm64":
            with zipfile.ZipFile(next((OUT / "deps").glob("*aarch64*.whl"))) as z:
                z.extractall(target)
    for p, base in BASES.items():
        arch = "arm64" if p == "aws_agentcore" else "amd64"
        (CONTEXT / ("Dockerfile." + p)).write_text(
            f"FROM {base}\nCOPY payload /app/v5\nCOPY {arch} /app/v5deps\nCOPY cloud_replay_tools.py cloud_v5_extra.py /app/\nENV E3_REPLAY_PAYLOAD=/app/v5 PYGAME_HIDE_SUPPORT_PROMPT=1\n"
        )
    # Legacy upstream packages are already in the base image.
    f = CONTEXT / "cloud_replay_tools.py"
    s = (
        f.read_text()
        .replace(
            "WORKLOAD = os.environ",
            'sys.path.insert(0,"/app/v5deps")\nWORKLOAD = os.environ',
        )
        .replace(
            'script = PAYLOAD / "filesystem-server',
            'script = Path("/app/replay") / "filesystem-server',
        )
    )
    f.write_text(s)


def main():
    load_dotenv(ROOT / ".env")
    stage()
    ecr = boto3.client("ecr")
    auth = ecr.get_authorization_token()["authorizationData"][0]
    host = auth["proxyEndpoint"].removeprefix("https://")
    user, pw = base64.b64decode(auth["authorizationToken"]).decode().split(":", 1)
    subprocess.run(
        ["docker", "login", host, "-u", user, "--password-stdin"],
        input=pw,
        text=True,
        check=True,
    )
    repo = os.environ["ECR_REPOSITORY_NAME"]

    def build(provider):
        arch = "arm64" if provider == "aws_agentcore" else "amd64"
        tag = "wabber-v5-" + provider
        subprocess.run(
            [
                "docker",
                "build",
                "--provenance=false",
                "--platform=linux/" + arch,
                "-f",
                str(CONTEXT / ("Dockerfile." + provider)),
                "-t",
                tag,
                str(CONTEXT),
            ],
            check=True,
        )
        image_id = subprocess.check_output(
            ["docker", "image", "inspect", tag, "--format", "{{.Id}}"], text=True
        ).strip()
        tag = tag + "-" + image_id.split(":")[1][:12]
        uri = host + "/" + repo + ":" + tag
        subprocess.run(["docker", "tag", image_id, uri], check=True)
        subprocess.run(["docker", "push", uri], check=True)
        obj = ecr.batch_get_image(repositoryName=repo, imageIds=[{"imageTag": tag}])[
            "images"
        ][0]
        m = json.loads(obj["imageManifest"])
        sha = obj["imageId"]["imageDigest"]
        if "manifests" in m:
            sha = next(
                i["digest"]
                for i in m["manifests"]
                if i.get("platform", {}).get("architecture") == arch
            )
        write(
            OUT / ("image-" + provider + ".json"),
            {
                "uri": host + "/" + repo + "@" + sha,
                "tag_uri": uri,
                "image_id": image_id,
            },
        )

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(build, BASES))


if __name__ == "__main__":
    main()
