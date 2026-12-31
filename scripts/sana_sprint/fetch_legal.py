"""Fetch only public legal documents for release notices (never model weights)."""

import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def main():
    sources = {
        "licenses/gemma/terms.md": "https://gemma.ai/resources/terms.md.txt",
        "licenses/gemma/prohibited-use.md": "https://gemma.ai/resources/prohibited-use.md.txt",
    }
    records = []
    for name, url in sources.items():
        with urllib.request.urlopen(url, timeout=60) as response:
            body = response.read()
        if not body.startswith(b"# Gemma"):
            raise ValueError(f"Unexpected legal document response: {url}")
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        records.append(
            {
                "file": name,
                "url": url,
                "sha256": hashlib.sha256(body).hexdigest(),
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
            }
        )
    Path("licenses/sources.json").write_text(json.dumps(records, indent=2) + "\n")
    print("Saved Gemma terms and prohibited-use policy; no model download.")


if __name__ == "__main__":
    main()
