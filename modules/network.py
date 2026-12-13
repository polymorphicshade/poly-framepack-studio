"""
Whether the app may use the internet.

Internet access is only needed to download models (and FFmpeg) the first time. Everything
else runs locally, so once the weights are cached the app works with no connection at all.

FRAMEPACK_OFFLINE picks the mode:
  auto  (default) go offline by itself when the Hugging Face Hub cannot be reached at startup
  true            never touch the network; models must already be downloaded
  false           always try the network (downloads fall back to the cache when it fails)

The --offline flag and an HF_HUB_OFFLINE=1 already in the environment both mean "true".

configure() must run before anything imports huggingface_hub, transformers or diffusers: they
read HF_HUB_OFFLINE once, at import, and ignore later changes.
"""

import os
import sys
import urllib.error
import urllib.request

MODE_ENV = "FRAMEPACK_OFFLINE"
PROBE_TIMEOUT = 3  # seconds

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _flag(value) -> str | None:
    """'true', 'false' or None (auto / unset / unrecognised) for an environment value."""
    value = (value or "").strip().lower()
    if value in _TRUE:
        return "true"
    if value in _FALSE:
        return "false"
    return None


def hub_reachable(timeout: float = PROBE_TIMEOUT) -> bool:
    """True when the Hugging Face Hub (or the mirror in HF_ENDPOINT) answers. Honours proxy settings."""
    endpoint = os.environ.get("HF_ENDPOINT") or "https://huggingface.co"
    try:
        urllib.request.urlopen(urllib.request.Request(endpoint, method="HEAD"), timeout=timeout)
        return True
    except urllib.error.HTTPError:
        return True  # it answered, just not with a 2xx
    except Exception:
        return False


def is_offline() -> bool:
    """Whether the app is running offline (set by configure(), or by HF_HUB_OFFLINE directly)."""
    return _flag(os.environ.get("HF_HUB_OFFLINE")) == "true"


def configure(argv=None) -> bool:
    """Decide the mode, set the environment the libraries read, and return True when offline."""
    argv = sys.argv[1:] if argv is None else argv
    mode = os.environ.get(MODE_ENV, "auto").strip().lower() or "auto"

    if "--offline" in argv:
        offline, reason = True, "--offline flag"
    elif is_offline():
        offline, reason = True, "HF_HUB_OFFLINE is set"
    elif _flag(mode) == "true":
        offline, reason = True, f"{MODE_ENV}={mode}"
    elif _flag(mode) == "false":
        offline, reason = False, f"{MODE_ENV}={mode}"
    else:
        if mode != "auto":
            print(f"Unrecognised {MODE_ENV}={mode!r}; using auto.")
        offline = not hub_reachable()
        reason = "the Hugging Face Hub is unreachable" if offline else "the Hugging Face Hub is reachable"

    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
        print(f"Offline mode ({reason}): only models already downloaded can be used.")
    else:
        print(f"Online mode ({reason}): missing models are downloaded when first needed.")
    return offline


def missing_model_message(what: str, where=None) -> str:
    """The error to show when a model is not downloaded and the app is offline."""
    fix = f"run the app once with internet access ({MODE_ENV}=auto or false) to download it"
    if where:
        fix = f"place it in {where}, or {fix}"
    return f"{what} is not downloaded and the app is running offline. To use it, {fix}."
