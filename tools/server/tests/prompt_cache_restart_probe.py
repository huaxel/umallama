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
from urllib.error import HTTPError, URLError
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
    # a load that cannot fit is killed by the OOM killer and looks like a flaky cache
    need_mib = float(os.environ.get("HALOBOX_PROBE_MIN_FREE_MIB", "1024"))
    with open("/proc/meminfo") as meminfo:
        available_mib = next(int(line.split()[1]) for line in meminfo if line.startswith("MemAvailable:")) / 1024
    if available_mib < need_mib:
        raise RuntimeError(f"needs {need_mib:.0f} MiB free, {available_mib:.0f} MiB available")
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


def chat_image(base, image_url, question="What colour is this image? Answer with one word."):
    payload = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": question},
        {"type": "image_url", "image_url": {"url": image_url}}]}],
        "temperature": 0, "max_tokens": 8}
    request = Request(f"{base}/v1/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=float(os.environ.get("HALOBOX_PROBE_REQUEST_SEC", "30"))) as response:
        return json.load(response)


def solid_png(rgb, size=64):
    """Smallest useful vision fixture; avoids a binary test asset and numpy."""
    import base64
    import struct
    import zlib

    raw = b"".join(b"\x00" + bytes(rgb) * size for _ in range(size))

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def check_adapters(args, root):
    """A startup adapter and its scale are part of the cache identity."""
    if not args.lora:
        raise ValueError("--adapter-checks requires --lora")
    # small workload: CPU loads of a large base model must still finish quickly
    prompt = "List the capital city. Return only the city name.\n" + "Reference: copper, nickel, tin.\n" * 6 + "Country: France\nCity:"
    n_predict = 4
    warm_extra = ("--lora", args.lora)
    other_extra = ("--lora-scaled", f"{args.lora}:0.5")
    cache = root / "adapter"
    cache.mkdir(mode=0o700)
    with server(args, cache, root / "adapter-seed.log", ctx=1024, limit=4096, extra_args=warm_extra) as base:
        cold = complete(base, prompt, n_predict=n_predict)
        complete(base, "Unrelated task: count to five.")
    with server(args, cache, root / "adapter-restart.log", ctx=1024, limit=4096, extra_args=warm_extra) as base:
        warm = complete(base, prompt, n_predict=n_predict)
        overridden = per_request_lora(base, prompt)
        changed = post_lora_adapters(base, [{"id": 0, "scale": 0.25}])
    if warm["timings"].get("cache_n", 0) == 0 or warm["timings"]["prompt_n"] * 2 >= cold["timings"]["prompt_n"]:
        raise AssertionError("startup adapter did not reuse the persisted prompt")
    if warm["content"] != cold["content"]:
        raise AssertionError(f"adapter restart output differs: {warm['content']!r} != {cold['content']!r}")
    if changed is None or changed.get("success"):
        raise AssertionError("changing adapter scales must be refused while disk cache is on")
    if overridden:
        raise AssertionError("a per-request adapter override must be refused while disk cache is on")
    with server(args, cache, root / "adapter-scale.log", ctx=1024, limit=4096, extra_args=other_extra) as base:
        rescaled = complete(base, prompt, n_predict=n_predict)
    if rescaled["timings"].get("cache_n") != 0:
        raise AssertionError("a different adapter scale reused another scale's state")
    print(f"Adapters: startup adapter reused {warm['timings']['cache_n']} of {cold['timings']['prompt_n']} tokens, "
          f"scale change refused ({changed.get('status')}), rescaled reuse {rescaled['timings'].get('cache_n')}")
    return cold


def per_request_lora(base, prompt):
    payload = {"prompt": prompt, "temperature": 0, "n_predict": 2, "cache_prompt": True,
               "lora": [{"id": 0, "scale": 0.5}]}
    request = Request(f"{base}/completion", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=30) as response:
            return bool(json.load(response).get("content") is not None)
    except HTTPError as err:
        if err.code not in (400, 501):
            raise
        return False
    except URLError as err:
        raise RuntimeError(f"server stopped answering after the adapter override: {err}") from None


def post_lora_adapters(base, body):
    request = Request(f"{base}/lora-adapters", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=15) as response:
            return json.load(response)
    except HTTPError as err:
        return {"success": False, "status": err.code, "body": err.read().decode(errors="replace")}


def cached_tokens(response):
    return (response.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)


def check_vision(args, root, prompt):
    """Text prompts reuse; media prompts are never persisted or restored."""
    if not args.mmproj:
        raise ValueError("--vision-checks requires --mmproj")
    extra = ("--mmproj", args.mmproj)
    image = solid_png((200, 30, 30))
    cache = root / "vision"
    cache.mkdir(mode=0o700)
    with server(args, cache, root / "vision-seed.log", extra_args=extra) as base:
        cold = complete(base, prompt)
        complete(base, "Unrelated task: count to five.")
        image_cold = chat_image(base, image)
        text_entries = list(cache.glob("slot-v1-*/entry-*"))
        # the image prompt must not have added an entry of its own
        image_tokens = image_cold.get("usage", {}).get("prompt_tokens", -1)
        if any(f"-{image_tokens}-" in path.name for path in text_entries):
            raise AssertionError("an image prompt was persisted to the disk cache")
        persisted = len(text_entries)
    with server(args, cache, root / "vision-restart.log", extra_args=extra) as base:
        warm = complete(base, prompt)
        image_warm = chat_image(base, image)
    if warm["timings"].get("cache_n", 0) == 0:
        raise AssertionError("text prompt on a vision model did not reuse the disk cache")
    if warm["content"] != cold["content"]:
        raise AssertionError("vision-model text restart output differs from cold")
    if image_warm["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0) != 0:
        raise AssertionError("an image prompt reused cached state")
    if cached_tokens(image_warm) != 0:
        raise AssertionError("an image prompt reused cached state")
    after = len(list(cache.glob("slot-v1-*/entry-*")))
    if after != persisted:
        raise AssertionError("the image request changed the persisted entry set")
    print(f"Vision: text reused {warm['timings']['cache_n']} tokens; image prompt "
          f"({image_tokens} tokens) stayed cold with {after} text entries")
    return cold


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
    modes.add_argument("--adapter-checks", action="store_true", help="verify startup adapters reuse cache and runtime scale changes are refused")
    modes.add_argument("--vision-checks", action="store_true", help="verify text reuse and that media prompts are never persisted")
    parser.add_argument("--lora", help="adapter GGUF for --adapter-checks")
    parser.add_argument("--mmproj", help="projector GGUF for --vision-checks")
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
        if args.adapter_checks:
            check_adapters(args, root)
            return
        if args.vision_checks:
            check_vision(args, root, original)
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
