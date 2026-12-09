"""Exercise the persistent cache on a private loopback server and a disposable model copy."""

import contextlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


@contextlib.contextmanager
def start_server(binary, model, cache, log, ubatch, *extra):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(endpoint, data=None):
        payload = json.dumps(data).encode() if data is not None else None
        req = urllib.request.Request(f"http://127.0.0.1:{port}{endpoint}", payload,
                                     {"Content-Type": "application/json"})
        with opener.open(req, timeout=15) as response:
            return json.load(response)

    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}
    with log.open("wb") as output:
        with subprocess.Popen([
            binary, "--model", str(model), "--offline", "--host", "127.0.0.1", "--port", str(port),
            "--parallel", "1", "-c", "128", "-t", "2", "-ngl", "0", "-ub", str(ubatch),
            "--ctx-checkpoints", "4", "--cache-ssd", str(cache), *extra,
        ], env=env, stdout=output, stderr=output) as proc:
            try:
                for _ in range(200):
                    if proc.poll() is not None:
                        raise RuntimeError(f"server exited with {proc.returncode}")
                    try:
                        if request("/health")["status"] == "ok":
                            break
                    except OSError:
                        pass
                    time.sleep(0.05)
                else:
                    raise RuntimeError("server did not start")
                yield request
            except Exception:
                print(log.read_text(errors="replace"), file=sys.stderr)
                raise
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()


def tiny_lora(weight):
    """Minimal rank-one F32 adapter for the stories15M fixture's 288x288 Q projection."""
    def string(value):
        data = value.encode()
        return struct.pack("=Q", len(data)) + data

    header = b"GGUF" + struct.pack("=IQQ", 3, 2, 3)
    for key, value in [("general.type", "adapter"), ("general.architecture", "llama"), ("adapter.type", "lora")]:
        header += string(key) + struct.pack("=I", 8) + string(value)
    for suffix, x, y, offset in [("a", 288, 1, 0), ("b", 1, 288, 288 * 4)]:
        header += string("blk.0.attn_q.weight.lora_" + suffix) + struct.pack("=IQQIQ", 2, x, y, 0, offset)
    return header + bytes(-len(header) % 32) + struct.pack("=f", weight) * 576


def main(binary, splitter, fixture):
    with tempfile.TemporaryDirectory(prefix="llama-ssd-identity-") as temp:
        root = Path(temp)
        cache = root / "cache"
        subprocess.run([splitter, "--split-max-tensors", "16", fixture, str(root / "story")],
                       check=True, timeout=15)
        shards = sorted(root.glob("story-*-of-*.gguf"))
        assert len(shards) > 1, shards
        model = shards[0]
        prompt = "Once upon a time there was a brave explorer who went into the forest. " * 6

        def complete(name, user="cache-user-a", ubatch=128):
            with start_server(binary, model, cache, root / f"{name}.log", ubatch) as request:
                return request("/completion", {
                    "prompt": prompt, "id_slot": 0, "cache_prompt": True,
                    "temperature": 0, "n_predict": 4, "llama_user_id": user,
                })

        cold = complete("cold")
        count = cold["timings"]["prompt_n"]
        assert count >= 64, cold["timings"]
        warm = complete("warm")
        assert warm["timings"]["prompt_n"] <= 2, warm["timings"]
        assert warm["content"] == cold["content"]
        other = complete("other-user", user="cache-user-b")
        assert other["timings"]["prompt_n"] == count, other["timings"]

        # Replace a non-primary shard without changing the model path, metadata, size, or mtime.
        # The new open handle has a different file identity.
        namespaces_before = list(cache.glob("model-*"))
        replacement = root / "replacement.gguf"
        shard = shards[-1]
        original_stat = shard.stat()
        shutil.copy2(shard, replacement)
        os.replace(replacement, shard)
        replaced_stat = shard.stat()
        assert (replaced_stat.st_size, replaced_stat.st_mtime_ns) == (original_stat.st_size, original_stat.st_mtime_ns)
        replaced = complete("replacement")
        assert replaced["timings"]["prompt_n"] == count, replaced["timings"]
        original_namespace, = namespaces_before
        assert (original_namespace / "u").is_dir()
        assert (original_namespace / "system").is_dir()
        assert len(list(cache.glob("model-*"))) == 2

        changed_context = complete("different-ubatch", ubatch=32)
        assert changed_context["timings"]["prompt_n"] == count, changed_context["timings"]
        assert len(list(cache.glob("model-*"))) == 3
        adapter = root / "adapter.gguf"
        adapter.write_bytes(tiny_lora(0.01))

        def with_adapter(scale):
            with start_server(binary, model, cache, root / "adapter.log", 128,
                              "--lora-scaled", f"{adapter}:{scale}") as request:
                payload = {"prompt": prompt, "temperature": 0, "cache_prompt": True,
                           "n_predict": 4, "llama_user_id": "cache-user-a"}
                result = request("/completion", payload)
                override = [{"id": 0, "scale": 0.25}]
                for path, body in [("/completion", dict(payload, lora=override)), ("/lora-adapters", override)]:
                    try:
                        request(path, body)
                    except urllib.error.HTTPError as error:
                        assert error.code == 501, error
                    else:
                        raise AssertionError(f"runtime adapter change accepted: {path}")
                return result

        seeded = with_adapter(1)
        assert seeded["timings"]["prompt_n"] == count  # must not hit the adapter-free entry
        reused = with_adapter(1)
        assert reused["timings"]["prompt_n"] <= 2 and reused["content"] == seeded["content"]
        assert with_adapter(0.5)["timings"]["prompt_n"] == count
        replacement_adapter = root / "new-adapter.gguf"
        replacement_adapter.write_bytes(tiny_lora(0.02))
        shutil.copystat(adapter, replacement_adapter)
        os.replace(replacement_adapter, adapter)  # same path, size, and mtime, different weights and inode
        assert with_adapter(1)["timings"]["prompt_n"] == count
        print(f"cold={count}, same identity={warm['timings']['prompt_n']}, other user/context/file={count}")


if __name__ == "__main__":
    main(*sys.argv[1:])
