"""Runtime bindings for the locally verified expansion workload."""

import hashlib
import hmac
import os
import pickle
import shutil
import sqlite3
import time
from contextlib import closing
from atsuite_sdk.abstract import registry
from atsuite_sdk.state import get_state_runtime

_nav_env = None


def register(workload):
    if workload == "AgentBenchDB":

        @registry.tool(access="r", domain="database")
        def query(sql: str, uid: str | None = None):
            path = get_state_runtime().session_dir(uid) / "task.sqlite"
            with closing(
                sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
            ) as db:
                db.enable_load_extension(False)
                db.execute("PRAGMA query_only=ON")
                if hasattr(db, "setlimit"):
                    db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 100000)
                allowed = {
                    sqlite3.SQLITE_SELECT,
                    sqlite3.SQLITE_READ,
                    sqlite3.SQLITE_FUNCTION,
                }
                db.set_authorizer(
                    lambda op, a, b, *_: (
                        sqlite3.SQLITE_OK
                        if op in allowed
                        and (
                            op != sqlite3.SQLITE_FUNCTION
                            or b not in {"load_extension", "readfile", "writefile"}
                        )
                        else sqlite3.SQLITE_DENY
                    )
                )
                deadline = time.monotonic() + 2
                db.set_progress_handler(lambda: int(time.monotonic() > deadline), 2000)
                cur = db.execute(sql)
                return {
                    "columns": [d[0] for d in cur.description],
                    "rows": cur.fetchmany(50),
                }
    elif workload == "BabyAI":

        @registry.tool(access="rw", domain="navigation")
        def step(action: str, uid: str | None = None):
            from minigrid.core.constants import IDX_TO_COLOR, IDX_TO_OBJECT

            if action not in {"left", "right", "forward", "pickup", "drop", "toggle"}:
                raise ValueError("Finished or invalid action")
            runtime = get_state_runtime()
            root = runtime.session_dir(uid)
            if runtime.runtime == "mcp":
                env = _nav_env
            else:
                payload = (root / "environment.pkl").read_bytes()
                if not hmac.compare_digest(
                    signature(uid, payload), (root / "environment.mac").read_bytes()
                ):
                    raise ValueError("Navigation state failed integrity check")
                env = pickle.loads(payload)
            ob, reward, done, truncated, _ = env.step(env.actions[action])
            save_env(root, uid, env)
            won = bool(done and reward > 0)
            if won:
                (root / "success").write_text("1")
            grid = ob["image"]
            visible = []
            for x in range(grid.shape[0]):
                for y in range(grid.shape[1]):
                    obj = IDX_TO_OBJECT[int(grid[x, y, 0])]
                    if obj not in ("unseen", "empty", "floor"):
                        visible.append(
                            [
                                x - grid.shape[0] // 2,
                                grid.shape[1] - 1 - y,
                                IDX_TO_COLOR[int(grid[x, y, 1])],
                                obj,
                            ]
                        )
            return {
                "mission": ob["mission"],
                "visible_right_forward_color_object": visible,
                "finished": bool(done or truncated),
                "success": won,
            }


def signature(uid, payload):
    return hmac.digest(
        bytes.fromhex(os.environ["E3_STATE_MAC"]),
        uid.encode() + b"\0" + payload,
        "sha256",
    )


def save_env(root, uid, env):
    payload = pickle.dumps(env, protocol=5)
    (root / "environment.pkl").write_bytes(payload)
    (root / "environment.mac").write_bytes(signature(uid, payload))


def initialize(spec, root, payload, uid):
    global _nav_env
    w = spec["workload"]
    if w == "Filesystem":
        for name, sha in spec["fixture"].items():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(payload / "blobs" / sha, target)
    elif w == "AgentBenchDB":
        shutil.copyfile(payload / "blobs" / spec["fixture"], root / "task.sqlite")
    elif w == "BabyAI":
        import gymnasium as gym
        import minigrid  # noqa: F401 -- registers the BabyAI environments with Gymnasium.

        env = gym.make(spec["env"]).unwrapped
        env.reset(seed=spec["seed"])
        if get_state_runtime().runtime == "mcp":
            _nav_env = env
        save_env(root, uid, env)


def verify(spec, root):
    if spec["workload"] == "BabyAI":
        return {"ok": (root / "success").is_file()}
    if spec["workload"] == "AgentBenchDB":
        return {
            "ok": hashlib.sha256((root / "task.sqlite").read_bytes()).hexdigest()
            == spec["fixture"]
        }
    expected = spec["reference"]
    files = {
        f.relative_to(root).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in root.rglob("*")
        if f.is_file()
    }
    output = expected.get("output")
    if output:
        if output not in files:
            return {"ok": False}
        del files[output]
        lines = [
            s.strip().replace(" ", "")
            for s in (root / output).read_text().splitlines()
            if s.strip()
        ]
        if sorted(lines) != sorted(expected["lines"]):
            return {"ok": False}
    return {"ok": files == expected["files"]}
