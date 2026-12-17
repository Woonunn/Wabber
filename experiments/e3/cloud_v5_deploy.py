"""Create dedicated v5 targets and verify resource settings without mutating the historical functions."""

import argparse
import fcntl
import json
import os
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
import boto3
from dotenv import load_dotenv
from experiments.e3.cloud_v5 import ROOT, OUT, read, write
from experiments.exp1.runner.deploy_e1a import agentcore_usage_delivery

SHORT = {
    "Filesystem": "fs",
    "ScientificComputation": "sci",
    "AgentBenchDB": "db",
    "BabyAI": "nav",
}


def persist(w, p, record):
    path = OUT / "expanded-deployments.json"
    with (OUT / "deployment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = read(path) if path.exists() else {}
        data[w + ":" + p] = record
        temp = path.with_suffix(".tmp")
        write(temp, data)
        temp.replace(path)
    print("ready", w, p, flush=True)


def create_aws(w, p):
    region = os.environ["AWS_REGION"]
    acct = os.environ["AWS_ACCOUNT_ID"]
    image = read(OUT / ("image-" + p + ".json"))
    name = "wabbv5_" + SHORT[w]
    env = {
        "PROJECT": "uaibs-" + acct,
        "E3_REPLAY_WORKLOAD": w,
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "ATSUITE_ALLOW_STATE_BOOTSTRAP": "false",
        "PROVIDER": p,
    }
    if w == "BabyAI":
        env.update(
            E3_STATE_MAC=secrets.token_hex(32),
            PYTHONPATH="/app/v5deps:/app/awsdeps:/app/deps:/app"
            if p == "aws_agentcore"
            else "/app/v5deps:/app",
        )
    if p == "aws_lambda":
        name = name.replace("_", "-") + "-lambda"
        env.update(
            ATSUITE_RUNTIME="function",
            ATSUITE_STATE_SERVICE=name,
            ATSUITE_EPHEMERAL_WORKSPACE="true",
        )
        api = boto3.client("lambda", region_name=region)
        try:
            func = api.get_function(FunctionName=name)
            assert func["Code"]["ResolvedImageUri"] == image["uri"]
        except api.exceptions.ResourceNotFoundException:
            api.create_function(
                FunctionName=name,
                Role=os.environ["AWS_LAMBDA_ROLE_ARN"],
                Code={"ImageUri": image["uri"]},
                PackageType="Image",
                Architectures=["x86_64"],
                ImageConfig={
                    "Command": [
                        "python",
                        "-c",
                        "import os,runpy;os.umask(0o022);runpy.run_module('atsuite_sdk.function',run_name='__main__')",
                    ]
                },
                MemorySize=3008,
                Timeout=900,
                EphemeralStorage={"Size": 2048},
                Environment={"Variables": env},
            )
        api.get_waiter("function_active_v2").wait(FunctionName=name)
        try:
            url = api.get_function_url_config(FunctionName=name)["FunctionUrl"]
        except api.exceptions.ResourceNotFoundException:
            url = api.create_function_url_config(FunctionName=name, AuthType="AWS_IAM")[
                "FunctionUrl"
            ]
        d = {
            "name": name,
            "endpoint": url,
            "memory_mb": 3008,
            "disk_mb": 2048,
            "log_group": "/aws/lambda/" + name,
        }
    else:
        api = boto3.client("bedrock-agentcore-control", region_name=region)
        env.update(ATSUITE_RUNTIME="mcp", ATSUITE_STATE_SERVICE=name)
        matches = [
            r
            for pg in api.get_paginator("list_agent_runtimes").paginate()
            for r in pg["agentRuntimes"]
            if r["agentRuntimeName"] == name
        ]
        if matches:
            rid = matches[0]["agentRuntimeId"]
        else:
            rid = api.create_agent_runtime(
                agentRuntimeName=name,
                agentRuntimeArtifact={
                    "containerConfiguration": {"containerUri": image["uri"]}
                },
                roleArn=os.environ["AWS_AGENTCORE_ROLE_ARN"],
                networkConfiguration={"networkMode": "PUBLIC"},
                protocolConfiguration={"serverProtocol": "MCP"},
                lifecycleConfiguration={
                    "idleRuntimeSessionTimeout": 300,
                    "maxLifetime": 900,
                },
                environmentVariables=env,
            )["agentRuntimeId"]
        for _ in range(120):
            rt = api.get_agent_runtime(agentRuntimeId=rid)
            if rt["status"] == "READY":
                break
            if rt["status"] == "FAILED":
                raise RuntimeError(str(rt.get("failureReason")))
            time.sleep(5)
        else:
            raise TimeoutError(rid)
        assert (
            rt["agentRuntimeArtifact"]["containerConfiguration"]["containerUri"]
            == image["uri"]
        )
        try:
            api.create_agent_runtime_endpoint(agentRuntimeId=rid, name="DEFAULT")
        except api.exceptions.ConflictException:
            pass
        arn = rt["agentRuntimeArn"]
        delivery = agentcore_usage_delivery(arn, rid, region)
        d = {
            "name": rid,
            "runtime_name": name,
            "runtime_arn": arn,
            "endpoint": f"https://bedrock-agentcore.{region}.amazonaws.com/runtimes/{quote(arn, safe='')}/invocations?qualifier=DEFAULT",
            "usage_log_group": delivery["log_group"],
            "memory_mb": None,
            "disk_mb": None,
        }
    persist(
        w,
        p,
        {
            **d,
            "workload": w,
            "provider": p,
            "image": image["uri"],
            "image_id": image["image_id"],
            "region": region,
            "state_bucket": env["PROJECT"],
        },
    )


def create_ali(w, p, uri, client, sls, overlay):
    from alibabacloud_fc20230330 import models as m

    session = p == "ali_agentrun"
    name = "wabbv5-" + SHORT[w] + ("-session-mcp" if session else "-fc-function")
    project = os.environ["ATSUITE_ALI_SLS_PROJECT"]
    try:
        current = client.get_function(name, m.GetFunctionRequest()).body
        assert current.custom_container_config.image == uri
    except Exception as e:
        if getattr(e, "status_code", None) != 404:
            raise
        sls.create_logstore(name)
        env = {k: os.environ[k] for k in ["OSS_ACCESS_KEY_ID", "OSS_ACCESS_KEY_SECRET"]}
        env.update(
            PROVIDER=p,
            PROJECT="wabber",
            ATSUITE_OSS_INTERNAL="true",
            ATSUITE_STATE_SERVICE=name,
            ATSUITE_MCP_NAME=name,
            ATSUITE_RUNTIME="mcp" if session else "function",
            E3_REPLAY_WORKLOAD=w,
            OPENBLAS_NUM_THREADS="2",
            OMP_NUM_THREADS="2",
            ATSUITE_EPHEMERAL_WORKSPACE="true",
        )
        if w == "BabyAI":
            env.update(
                E3_STATE_MAC=secrets.token_hex(32),
                PYTHONPATH="/app/v5deps:/app:/app/.python_user/lib/python3.12.12/site-packages",
            )
        args = dict(
            function_name=name,
            runtime="custom-container",
            cpu=2,
            memory_size=4096,
            disk_size=10240,
            timeout=900,
            instance_concurrency=200 if session else 1,
            custom_container_config=m.CustomContainerConfig(
                image=uri,
                port=8000 if session else 9000,
                command=[
                    "python",
                    "-m",
                    "atsuite_sdk.mcp_server" if session else "atsuite_sdk.function",
                ],
            ),
            environment_variables=env,
            log_config=m.LogConfig(
                project=project,
                logstore=name,
                enable_instance_metrics=True,
                enable_request_metrics=True,
            ),
        )
        if overlay:
            opts, boot = overlay
            env.update(E3_BUNDLE_KEY=opts["key"], E3_BUNDLE_SHA=opts["sha"])
            args["custom_container_config"].command = ["python", "-c", boot]
        if session:
            args.update(
                session_affinity="MCP_STREAMABLE",
                instance_isolation_mode="SESSION_EXCLUSIVE",
                session_affinity_config=json.dumps(
                    {
                        "sessionConcurrencyPerInstance": 1,
                        "SessionTTLInSeconds": 1800,
                        "SessionIdleTimeoutInSeconds": 300,
                    }
                ),
            )
        client.create_function(
            m.CreateFunctionRequest(body=m.CreateFunctionInput(**args))
        )
    trigger = name + "-trigger"
    try:
        ep = client.get_trigger(name, trigger).body
    except Exception as e:
        if getattr(e, "status_code", None) != 404:
            raise
        ep = client.create_trigger(
            name,
            m.CreateTriggerRequest(
                body=m.CreateTriggerInput(
                    trigger_name=trigger,
                    trigger_type="http",
                    trigger_config=json.dumps(
                        {
                            "authType": "function",
                            "disableURLInternet": False,
                            "methods": ["GET", "POST", "PUT", "DELETE"],
                        }
                    ),
                )
            ),
        ).body
    for _ in range(120):
        cur = client.get_function(name, m.GetFunctionRequest()).body
        if cur.state in (None, "Active") and cur.last_update_status in (
            None,
            "Successful",
        ):
            break
        if cur.state == "Failed" or cur.last_update_status == "Failed":
            raise RuntimeError(str(cur.state_reason))
        time.sleep(5)
    else:
        raise TimeoutError(name)
    persist(
        w,
        p,
        {
            "name": name,
            "endpoint": ep.http_trigger.url_internet,
            "fc_signed": True,
            "provider": p,
            "workload": w,
            "image": uri,
            "memory_mb": cur.memory_size,
            "cpu": cur.cpu,
            "disk_mb": cur.disk_size,
            "logstore": name,
            "project": project,
        },
    )


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("provider", choices=["aws_lambda", "aws_agentcore"])
    a = arg.parse_args()
    load_dotenv(ROOT / ".env")

    def one(pair):
        w, p = pair
        try:
            create_aws(w, p)
        except Exception as e:
            # Cloud SDK errors may contain registry credentials; persist only the service's error code.
            print(
                "deployment failed",
                w,
                p,
                type(e).__name__,
                getattr(e, "code", None)
                or getattr(e, "response", {}).get("Error", {}).get("Code"),
                flush=True,
            )
            raise RuntimeError("Deployment failed for " + w + ":" + p) from None

    providers = (a.provider,)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, [(w, p) for w in SHORT for p in providers]))


if __name__ == "__main__":
    main()
