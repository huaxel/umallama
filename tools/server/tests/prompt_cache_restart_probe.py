#!/usr/bin/env python3
"""Offline restart-cache contract: python3 prompt_cache_restart_probe.py BIN MODEL PORT."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen


@contextmanager
def server(args, cache_dir, log_path, *, ctx=2048, limit=256, extra_args=()):
    with socket.socket() as check:
        check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        check.bind(("127.0.0.1", args.port))
    command = [args.binary, "-m", args.model, "--host", "127.0.0.1", "--port", str(args.port),
               "-ngl", "0", "-t", "2", "-c", str(ctx), "-np", "2", "--kv-unified",
               "--cache-ram", "0", "--reasoning", "off", "--no-warmup"]
    if cache_dir is not None:
        command += ["--cache-dir", str(cache_dir), "--cache-dir-max", str(limit)]
    command.extend(extra_args)
    with log_path.open("wb") as log:
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as proc:
            try:
                base = f"http://127.0.0.1:{args.port}"
                # CPU loads of larger models exceed the default; keep it overridable.
                start_sec = float(os.environ.get("HALOBOX_PROBE_START_SEC", "30"))
                deadline = time.monotonic() + start_sec
                while time.monotonic() < deadline and proc.poll() is None:
                    try:
                        with urlopen(f"{base}/health", timeout=1) as response:
                            if json.load(response).get("status") == "ok":
                                break
                    except OSError:
                        pass
                    time.sleep(0.1)
                else:
                    raise RuntimeError(f"Server did not start:\n{log_path.read_text()[-4000:]}")
                yield base
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=float(os.environ.get("HALOBOX_PROBE_STOP_SEC", "30")))


def complete(base, prompt, *, cache_prompt=True, n_predict=8):
    payload = {"prompt": prompt, "temperature": 0, "n_predict": n_predict, "cache_prompt": cache_prompt}
    request = Request(f"{base}/completion", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=float(os.environ.get("HALOBOX_PROBE_REQUEST_SEC", "30"))) as response:
        return json.load(response)


def draft_metrics(base):
    with urlopen(f"{base}/metrics", timeout=10) as response:
        body = response.read().decode()
    counters = dict(re.findall(r"^llamacpp:spec_decode_num_(\w+)_total ([\d.e+]+)$", body, re.MULTILINE))
    return {key: int(float(counters[key])) for key in ("draft_tokens", "accepted_tokens", "drafts")}


def check_shard_identity(args, root, prompt):
    first = Path(args.model).absolute()
    pattern = re.fullmatch(r"(.+)-00001-of-(\d{5})\.gguf", first.name)
    if not pattern or int(pattern[2]) < 2:
        raise ValueError("Shard identity check requires the first shard of a split model")
    overlay = root / "model"
    overlay.mkdir()
    sources = []
    for i in range(1, int(pattern[2]) + 1):
        source = first.with_name(f"{pattern[1]}-{i:05d}-of-{pattern[2]}.gguf")
        link = overlay / source.name
        link.symlink_to(source.resolve(strict=True))
        sources.append((source, link))
    test = argparse.Namespace(**vars(args))
    test.model = str(overlay / first.name)
    cache = root / "shard-cache"
    cache.mkdir(mode=0o700)
    with server(test, cache, root / "shard-seed.log") as base:
        cold = complete(base, prompt)
        complete(base, "Unrelated task: count to five.")
    with server(test, cache, root / "shard-warm.log") as base:
        warm = complete(base, prompt)
    if warm["timings"]["prompt_n"] * 2 >= cold["timings"]["prompt_n"]:
        raise AssertionError("Unchanged split model did not reuse the prompt")

    source, link = sources[-1]
    replacement = overlay / "replacement.gguf"
    shutil.copy2(source, replacement)
    old_stat, new_stat = source.stat(), replacement.stat()
    if (old_stat.st_size, old_stat.st_mtime_ns) != (new_stat.st_size, new_stat.st_mtime_ns):
        raise AssertionError("Later-shard replacement must preserve size and mtime")
    link.unlink()  # only our scratch symlink; never alter model files
    link.symlink_to(replacement)
    with server(test, cache, root / "shard-replaced.log") as base:
        changed = complete(base, prompt)
    if changed["timings"].get("cache_n") != 0 or changed["timings"]["prompt_n"] != cold["timings"]["prompt_n"]:
        raise AssertionError("Replacing a later shard reused incompatible disk state")
    if not cold["content"].strip() or not (cold["content"] == warm["content"] == changed["content"]):
        raise AssertionError("Equivalent split weights changed the output")
    print(f"Later-shard replacement: cached {warm['timings']['cache_n']} → {changed['timings']['cache_n']} tokens; output unchanged")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("model")
    parser.add_argument("port", type=int)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--storage-checks", action="store_true", help="verify storage and locking (uses PORT and PORT+1)")
    modes.add_argument("--shard-identity-checks", action="store_true", help="verify that replacing a later shard invalidates cache")
    modes.add_argument("--mtp-checks", action="store_true", help="verify native MTP target and draft restore on an MTP GGUF")
    args = parser.parse_args()
    repeats = 10 if args.mtp_checks else 45
    prefix = "List the capital city. Return only the city name.\n" + "Reference material: copper, nickel, tin.\n" * repeats
    original = prefix + "Country: France\nCity:"
    changed = prefix + "Country: Japan\nReturn the capital of Japan, not of France.\nCity:"
    cold_outputs = []
    mtp = ("--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-p-min", "0.3",
           "--metrics", "--log-verbosity", "4", "--load-mode", "mmap", "--no-repack") if args.mtp_checks else ()
    n_predict = 16 if args.mtp_checks else 8
    with tempfile.TemporaryDirectory(prefix="halobox-restart-") as tmp:
        root = Path(tmp)
        if args.shard_identity_checks:
            check_shard_identity(args, root, original)
            return
        for name, prompt in (("exact", original), ("changed", changed)):
            cache = root / name
            cache.mkdir(mode=0o700)
            with server(args, cache, root / "seed.log", extra_args=mtp) as base:
                complete(base, original, n_predict=n_predict)
                complete(base, "Unrelated task: count to five.")
            with server(args, cache, root / "restart.log", extra_args=mtp) as base:
                warm = complete(base, prompt, n_predict=n_predict)
                if args.mtp_checks:
                    drafts = draft_metrics(base)
            with server(args, None, root / "cold.log", extra_args=mtp) as base:
                cold = complete(base, prompt, n_predict=n_predict)
            if args.mtp_checks:
                log = (root / "restart.log").read_text()
                hit = "restored disk prompt cache" in log
                if name == "exact" and (not hit or "restored the draft state" not in log):
                    raise AssertionError("Exact request did not restore both target and draft")
                if name == "changed" and hit:
                    raise AssertionError("Changed MTP request should not restore disk state")
                if drafts["draft_tokens"] <= 0 or drafts["drafts"] <= 0:
                    raise AssertionError(f"{name}: no native draft verification: {drafts}")
                print(f"{name}: native MTP verified drafts: {drafts}")
            w, c = warm["timings"], cold["timings"]
            print(f"{name}: restart evaluated {w['prompt_n']}, cached {w.get('cache_n')}; cold evaluated {c['prompt_n']}")
            if not cold['content'].strip() or warm['content'] != cold['content']:
                raise AssertionError(f"{name}: restart output differs from cold output: {warm['content']!r} != {cold['content']!r}")
            cold_outputs.append(cold['content'].strip())
            if args.mtp_checks and name == "changed":
                if w["prompt_n"] != c["prompt_n"] or w.get("cache_n") != 0:
                    raise AssertionError("Changed MTP request did not take the cold path")
            elif w['prompt_n'] * 2 >= c['prompt_n']:
                raise AssertionError(f"{name}: did not reuse most of the prompt after restart")
        if args.storage_checks:
            entries = list((root / "exact").glob("slot-v1-*/entry-*"))
            if not entries or any(path.stat().st_mode & 0o077 for path in entries):
                raise AssertionError("Expected private persisted entries")
            if sum(path.stat().st_size for path in entries) > 256 * 1024**2:
                raise AssertionError("Disk cache exceeded its configured limit")
            with server(args, root / "exact", root / "opt-out.log") as base:
                opt_out = complete(base, original, cache_prompt=False)
            with server(args, root / "exact", root / "incompatible.log", ctx=3072) as base:
                incompatible = complete(base, original)
            with server(args, root / "exact", root / "disabled.log", limit=0) as base:
                disabled = complete(base, original)
            for name, response in (("opt-out", opt_out), ("other context", incompatible), ("disabled", disabled)):
                if response["timings"].get("cache_n") != 0:
                    raise AssertionError(f"{name}: unexpected cache hit")
            insecure = root / "insecure"
            insecure.mkdir()
            insecure.chmod(0o755)
            try:
                with server(args, insecure, root / "insecure.log"):
                    raise AssertionError("Non-private directory was accepted")
            except RuntimeError as err:
                if "must be private and owner-controlled" not in str(err):
                    raise
            second = argparse.Namespace(**vars(args))
            second.port += 1
            with server(args, root / "exact", root / "owner.log"):
                try:
                    with server(second, root / "exact", root / "contender.log"):
                        raise AssertionError("Two writers acquired the same cache namespace")
                except RuntimeError as err:
                    if "configuration directory is already in use" not in str(err):
                        raise
            print("Storage checks: permissions, exclusive writer, size bound, opt-out, identity isolation, and disabled cache passed")
    if cold_outputs[0] == cold_outputs[1]:
        raise AssertionError("Changed-suffix fixture does not distinguish the two answers")


if __name__ == "__main__":
    main()
