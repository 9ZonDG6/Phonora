"""Download the pinned inputs for one experiment. Inference uses local paths."""

import argparse
import hashlib
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSETS = ROOT / ".e0"
TOUCAN_SOURCE = "https://github.com/DigitalPhonetics/IMS-Toucan.git"
TOUCAN_CODE = "3cc2094d9c7123336eda7e299ac0bc90319ca9ff"
TOUCAN_REPO = "Flux9665/ToucanTTS"
TOUCAN_REV = "e0afe0ef703d2178dd7dc74ec298693ddb10e720"
TOUCAN_WEIGHTS = {
    "ToucanTTS.pt": "b36d5d79669ef2b36b1edbf6196132ba95c9e6b03c799d679191e259fe561a59",
    "Vocoder.pt": "3f4fa1ea04b2f723cdf4b7fed3ccc73b07fd8dd84723f1e8bc7dee80094ffdbf",
}
KOKORO_REPO = "zaakirio/kokoro-ru"
KOKORO_REV = "d649c57b239b18c4c384378127cbf01dba039bc1"
KOKORO_WEIGHTS = {
    "kokoro-ru-v2-base.pth": "3bbee5bc05cfa182afc365b9116eaed8355f939c3c0af8aa0e43fdc45343ca15",
    "voices/sveta.pt": "248c00e98f7ce20c31ff5537b52ea3d3b204a58845d86da73960f30f112f60a7",
}
ACCENT_REPO = "ruaccent/accentuator"
ACCENT_REV = "b78ae5ea1e62beaf138bed1865cd8c3b0b5ca855"
ACCENT_DIRS = ("nn/nn_accent", "nn/nn_omograph/turbo3.1", "nn/nn_yo_homograph_resolver",
               "nn/nn_stress_usage_predictor")
ACCENT_FILES = tuple(f"dictionary/{name}.json.gz" for name in ("accents", "omographs", "yo_words", "yo_homographs"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_weights(directory, expected):
    actual = {}
    for name, digest in expected.items():
        path = directory / name
        if not path.is_file():
            raise ValueError(f"Нет файла {path}. Запустите python -m research.assets.")
        actual[name] = sha256(path)
        if actual[name] != digest:
            raise ValueError(f"SHA-256 не совпадает для {path}")
    return actual


def verify_toucan_code(directory):
    if not (directory / ".git").is_dir():
        raise ValueError(f"Нет исходников Toucan в {directory}. Запустите python -m research.assets.")
    git = ["git", "-C", str(directory)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output([*git, "status", "--porcelain"], text=True).strip()
    if revision != TOUCAN_CODE or changes:
        raise ValueError(f"В {directory} требуется чистая ревизия Toucan {TOUCAN_CODE}")


def prepare(engine, root, with_text=False):
    from huggingface_hub import snapshot_download

    root.mkdir(parents=True, exist_ok=True)
    if engine == "toucan":
        source = root / "toucan"
        git = ["git", "-C", str(source)]
        if not (source / ".git").exists():
            source.mkdir(exist_ok=True)
            subprocess.run([*git, "init"], check=True)
        head = subprocess.run([*git, "rev-parse", "--verify", "HEAD"], capture_output=True)
        if head.returncode:
            subprocess.run([*git, "fetch", "--depth", "1", TOUCAN_SOURCE, TOUCAN_CODE], check=True)
            subprocess.run([*git, "checkout", "--detach", "FETCH_HEAD"], check=True)
        verify_toucan_code(source)
        repo, revision, weights = TOUCAN_REPO, TOUCAN_REV, TOUCAN_WEIGHTS
        extras = []
    else:
        repo, revision, weights = KOKORO_REPO, KOKORO_REV, KOKORO_WEIGHTS
        extras = ["config.json"]
        if with_text:
            extras.extend(["ru_g2p.py", "espeak-data/*"])
    directory = root / f"{engine}-assets"
    missing = [name for name, digest in weights.items()
               if not (directory / name).is_file() or sha256(directory / name) != digest]
    patterns = [*missing, *extras]
    if patterns:
        snapshot_download(repo, revision=revision, local_dir=directory, allow_patterns=patterns)
    print(verify_weights(directory, weights))
    if engine == "kokoro" and with_text:
        snapshot_download(ACCENT_REPO, revision=ACCENT_REV, local_dir=root / "ruaccent-assets",
                          allow_patterns=[*ACCENT_FILES, *(f"{name}/*" for name in ACCENT_DIRS)],
                          ignore_patterns=["nn/nn_accent/big.onnx"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Загрузка фиксированной версии модели для E0.")
    parser.add_argument("engine", choices=["toucan", "kokoro"])
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--with-text", action="store_true", help="Дополнительные ресурсы русского G2P Kokoro RU")
    args = parser.parse_args()
    prepare(args.engine, args.assets.resolve(), args.with_text)
