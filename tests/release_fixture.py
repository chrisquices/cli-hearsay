#!/usr/bin/env python3
"""Local git and gh stand-ins for test_release.py. Never contact a remote."""
import hashlib
import json
import os
from pathlib import Path
import sys

state = Path("release.json")
release = json.loads(state.read_text())
assets = release["assets"]
failure = os.environ["FAILURE"]
args = sys.argv[1:]


def save():
    state.write_text(json.dumps(release))


def api():
    route = next(a for a in args if a.startswith("repos/")).split("/", 3)[3]
    method = args[args.index("--method") + 1] if "--method" in args else "GET"
    if route == "git/ref/heads/main":
        print(release["head"])
    elif route == "releases":
        if method == "POST" or release["published"]:
            print(8)
    elif route == "releases/8" and method == "GET":
        print(json.dumps({"assets": list(assets.values())}))
    elif route == "releases/8" and method == "PATCH":
        if failure == "metadata":
            sys.exit(1)
        release["published"] = True
    elif route.startswith("releases/assets/"):
        key = route.split("/")[-1]
        if method == "DELETE":
            del assets[key]
        elif method == "PATCH":
            name = args[-1].removeprefix("name=")
            if failure == "rename" and key == "11" and name == "hearsay.zip.002":
                sys.exit(1)
            if any(a["name"] == name and k != key for k, a in assets.items()):
                sys.exit("Duplicate asset name")
            assets[key]["name"] = name
        else:
            sys.exit("Unexpected asset operation")
    else:
        sys.exit(f"Unexpected API call {method} {route}")


if Path(sys.argv[0]).name == "git":
    if failure == "tag":
        sys.exit(1)
    release["tag"] = args[-1].split(":")[0]
elif args[:2] == ["release", "upload"]:
    for i, src in enumerate(args[3:5], start=10):
        path = Path(src)
        assets[str(i)] = dict(id=i, name=path.name, state="uploaded",
                              digest="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest())
        if failure == "upload":
            save()
            sys.exit(1)
    if failure == "stale":
        release["head"] = "later"
    if failure == "corrupt":
        assets["11"]["digest"] = "sha256:broken"
elif args[:2] == ["release", "delete-asset"]:
    release["assets"] = {k: v for k, v in assets.items() if v["name"] != args[3]}
elif args[0] == "api":
    api()
else:
    sys.exit(f"Unexpected command {args}")
save()
