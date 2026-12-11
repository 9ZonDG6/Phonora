"""Thin adapters for the two pinned models tested in E0."""

from dataclasses import dataclass
import math
import sys

import torch

from research.assets import (
    ACCENT_DIRS, ACCENT_FILES, ACCENT_REPO, ACCENT_REV, KOKORO_REPO, KOKORO_REV, KOKORO_WEIGHTS, TOUCAN_CODE, TOUCAN_REPO,
    TOUCAN_REV, TOUCAN_WEIGHTS, sha256, verify_toucan_code, verify_weights,
)
from research.ipa import parse_ipa


@dataclass(frozen=True)
class Control:
    kind: str = "natural"
    factor: float = 1.0
    span: tuple[int, int] | None = None


# These names refer to features of the pinned Toucan checkpoint.
TOUCAN_MODIFIERS = {
    "ː": "lengthened", "ˑ": "half-length", "̆": "shortened", "̃": "nasal",
    "ʲ": "palatal", "ʰ": "aspirated", "ʷ": "labial-velar", "ˠ": "velar",
    "ˤ": "pharyngal", "ˀ": "glottal", "ʼ": "ejective", "̹": "rounded",
    "̞": "open", "̪": "dental", "̬": "voiced", "̝": "close", "̈": "central",
    "̜": "unrounded", "̥": "unvoiced", "˥": "very-high-tone", "˦": "high-tone",
    "˧": "mid-tone", "˨": "low-tone", "˩": "very-low-tone",
}
TOUCAN_BASE_ALIASES = {"g": "ɡ"}
KOKORO_AFFRICATES = {
    ("t", "s"): "ʦ", ("d", "z"): "ʣ", ("t", "ʃ"): "ʧ", ("d", "ʒ"): "ʤ",
    ("t", "ɕ"): "ʨ", ("d", "ʑ"): "ʥ",
}


class Toucan:
    def __init__(self, root, device):
        source = root / "toucan"
        directory = root / "toucan-assets"
        verify_toucan_code(source)
        self.weights = verify_weights(directory, TOUCAN_WEIGHTS)
        sys.path.insert(0, str(source))

        import espeakng_loader
        from phonemizer.backend import EspeakBackend
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        from Modules.ToucanTTS.InferenceToucanTTS import ToucanTTS
        from Modules.Vocoder.HiFiGAN_Generator import HiFiGAN
        from Preprocessing.TextFrontend import ArticulatoryCombinedTextFrontend, get_language_id
        from Preprocessing.articulatory_features import get_feature_to_index_lookup

        self.device = device
        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        # Check eSpeak before constructing the upstream frontend, which has a Transphone fallback.
        if not EspeakBackend.is_available() or not EspeakBackend.is_supported_language("ru"):
            raise ValueError("Русский eSpeak NG недоступен")
        self.frontend = ArticulatoryCombinedTextFrontend(language="rus", device=str(device))
        self.features = get_feature_to_index_lookup()
        self.table = self.frontend.phone_to_vector
        self.language_id = get_language_id("rus").to(device)

        with torch.no_grad():
            checkpoint = torch.load(directory / "ToucanTTS.pt", map_location="cpu", weights_only=True)
            self.acoustic = ToucanTTS(weights=checkpoint["model"], config=checkpoint["config"])
            self.acoustic.store_inverse_all()
            self.embedding = checkpoint["default_emb"].to(device)
            del checkpoint
            self.acoustic.to(device).eval()
            self.vocoder = HiFiGAN()
            self.vocoder.load_state_dict(torch.load(directory / "Vocoder.pt", map_location="cpu", weights_only=True))
            self.vocoder.remove_weight_norm()
            self.vocoder.to(device).eval()
        self.metadata = {
            "repo": TOUCAN_REPO, "weights_revision": TOUCAN_REV, "code_revision": TOUCAN_CODE,
            "weights_sha256": self.weights, "voice": "default_emb", "language": "rus",
            "espeak_version": list(EspeakBackend.version()), "sample_rate": 24000,
            "prosody_creativity": 0.1,
        }

    def encode_element(self, element):
        if element.kind != "segment":
            symbol = {",": "~", ";": "~", ":": "~", "…": "."}.get(element.text, element.text)
            if symbol not in self.table:
                raise ValueError(f"Toucan не кодирует знак {element.text!r}")
            return self.table[symbol].copy(), symbol

        if len(element.bases) != 1:
            raise ValueError(f"Toucan не кодирует связанную аффрикату {element.text!r} одним элементом")
        base = TOUCAN_BASE_ALIASES.get(element.bases[0], element.bases[0])
        if base not in self.table:
            raise ValueError(f"В таблице Toucan нет {base!r}")
        vector = self.table[base].copy()
        if element.stress == "ˌ":
            raise ValueError("Toucan различает только основное ударение ˈ")
        if element.stress:
            vector[self.features["stressed"]] = 1
        for mark in element.marks:
            if mark not in TOUCAN_MODIFIERS:
                raise ValueError(f"Toucan не кодирует диакритику {mark!r} в {element.text!r}")
            index = self.features[TOUCAN_MODIFIERS[mark]]
            if vector[index]:
                raise ValueError(f"У Toucan нет отдельного признака для {mark!r} в {element.text!r}")
            vector[index] = 1
        return vector, element.stress + base + "".join(element.marks)

    def prepare(self, source, mode):
        if mode == "ipa":
            text, notation, elements = parse_ipa(source)
            encoded = []
            for element in elements:
                if element.text == "." and element.stop != len(text):
                    raise ValueError("Toucan трактует точку как конец фразы, граница слога недоступна")
                encoded.append(self.encode_element(element))
            vectors, labels = zip(*encoded)
            labels = ["~", *labels, "~", "#"]
            tensor = torch.tensor([self.table["~"], *vectors, self.table["~"], self.table["#"]])
            metadata = {
                "ipa_nfd": text, "notation": notation, "symbols": labels,
                "element_to_row": list(range(1, len(elements) + 1)),
                "changed_encodings": [[e.text, label] for e, label in zip(elements, labels[1:]) if e.text != label],
            }
        else:
            raw = self.frontend.phonemizer_backend.phonemize([source], strip=True)[0]
            phones = self.frontend.postprocess_phoneme_string(raw, True, True, False)
            aliases = phones.replace("ɚ", "ə").replace("ᵻ", "ɨ")
            tensor = self.frontend.string_to_tensor(phones, input_phonemes=True, handle_missing=False)
            metadata = {"g2p": "espeak-ng + Toucan postprocess", "raw_g2p": raw, "model_phones": aliases}
        if not tensor[:, self.features["phoneme"]].any():
            raise ValueError("Toucan не получил звуковых признаков")
        return tensor, metadata

    @torch.inference_mode()
    def synthesize(self, prepared, metadata, control, seed):
        phones = prepared.to(self.device)
        phoneme_rows = phones[:, self.features["phoneme"]].bool()
        selected = phoneme_rows.clone()
        if control.span is not None:
            rows = metadata.get("element_to_row")
            start, stop = control.span
            if rows is None or not 0 <= start < stop <= len(rows):
                raise ValueError("Нужен существующий диапазон элементов ручной МФА (начало:конец)")
            selected[:rows[start]] = False
            selected[rows[stop - 1] + 1:] = False
            if not selected.any():
                raise ValueError("В выбранном диапазоне нет звуковых элементов")

        kwargs = dict(utterance_embedding=self.embedding, lang_id=self.language_id,
                      return_duration_pitch_energy=True, prosody_creativity=0.1)
        requested = {}
        if control.kind != "natural":
            torch.manual_seed(seed)
            _, durations, pitch, energy = self.acoustic(phones, **kwargs)
            curves = {"duration": durations.clone(), "pitch": pitch.clone(), "energy": energy.clone()}
            if control.kind != "baseline":
                values = curves[control.kind]
                changed = values[selected] * control.factor
                if control.kind == "duration":
                    changed = torch.where(values[selected] > 0, changed.round().clamp(min=1), 0).long()
                values[selected] = changed
            requested = {key: value.cpu().tolist() for key, value in curves.items()}
            kwargs.update(durations=curves["duration"].unsqueeze(0),
                          pitch=curves["pitch"].unsqueeze(0), energy=curves["energy"].unsqueeze(0))

        torch.manual_seed(seed)
        mel, durations, pitch, energy = self.acoustic(phones, **kwargs)
        audio = self.vocoder(mel.unsqueeze(0)).reshape(-1).cpu().numpy()
        internal = {
            "duration_frames": durations.cpu().tolist(), "pitch_model_units": pitch.cpu().tolist(),
            "energy_model_units": energy.cpu().tolist(), "requested_curves": requested,
            "frame_samples": 384, "selected_rows": selected.nonzero().flatten().cpu().tolist(),
        }
        return audio, internal


class Kokoro:
    def __init__(self, root, device):
        from kokoro import KModel

        self.directory = root / "kokoro-assets"
        self.accent_directory = root / "ruaccent-assets"
        self.weights = verify_weights(self.directory, KOKORO_WEIGHTS)
        config = self.directory / "config.json"
        self.model = KModel(repo_id=KOKORO_REPO, config=str(config),
                            model=str(self.directory / "kokoro-ru-v2-base.pth")).to(device).eval()
        self.voice = torch.load(self.directory / "voices/sveta.pt", map_location="cpu", weights_only=True)
        self.g2p = None
        self.g2p_metadata = None
        self.metadata = {
            "repo": KOKORO_REPO, "weights_revision": KOKORO_REV, "weights_sha256": self.weights,
            "config_sha256": sha256(config), "voice": "sveta", "sample_rate": 24000,
        }

    def load_g2p(self):
        from importlib.util import module_from_spec, spec_from_file_location
        from phonemizer.backend import EspeakBackend
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        from misaki import espeak as misaki_espeak
        from ruaccent import RUAccent

        script = self.directory / "ru_g2p.py"
        data = self.directory / "espeak-data"
        files = [*ACCENT_FILES, *(f"{name}/model.onnx" for name in ACCENT_DIRS)]
        if not script.is_file() or not (data / "ru_dict").is_file() or any(
            not (self.accent_directory / name).is_file() for name in files
        ):
            raise ValueError("Для текста сначала загрузите Kokoro RU через research.assets kokoro --with-text")
        spec = spec_from_file_location("kokoro_ru_g2p", script)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)

        # Use the author's pronunciation rules with explicit local RUAccent assets.
        class LocalRuG2P(module.RuG2P):
            def __init__(self):
                EspeakWrapper.set_data_path(str(data))
                self._espeak = misaki_espeak.EspeakG2P(language="ru")
                self._accent = RUAccent()
                self._accent.load(omograph_model_size="turbo3.1", use_dictionary=True,
                                  workdir=str(accent_directory), device="CPU", tiny_mode=False)
                module._patch_token_type_ids(self._accent)
                self.vocab = vocab
                self.reduction = True

        accent_directory = self.accent_directory
        vocab = set(self.model.vocab)
        self.g2p = LocalRuG2P()
        self.g2p_metadata = {
            "g2p": "Kokoro RU RuG2P", "g2p_sha256": sha256(script),
            "espeak_version": list(EspeakBackend.version()), "espeak_ru_dict_sha256": sha256(data / "ru_dict"),
            "accentuator": {"repo": ACCENT_REPO, "revision": ACCENT_REV, "device": "cpu",
                            "sha256": {name: sha256(accent_directory / name) for name in files}},
        }

    def prepare(self, source, mode):
        if mode == "ipa":
            text, notation, elements = parse_ipa(source)
            mapped = []
            for element in elements:
                token = element.text
                if element.bases == ("g",):
                    token = token.replace("g", "ɡ")
                if len(element.bases) > 1:
                    affricate = KOKORO_AFFRICATES.get(element.bases)
                    if not affricate or element.marks:
                        raise ValueError(f"Kokoro RU не кодирует аффрикату {element.text!r}")
                    token = element.stress + affricate
                mapped.append(token)
            phones = "".join(mapped)
            metadata = {"ipa_nfd": text, "notation": notation,
                        "changed_encodings": [[e.text, m] for e, m in zip(elements, mapped) if e.text != m]}
        else:
            if self.g2p is None:
                self.load_g2p()
            accentuated = self.g2p.accentuate(self.g2p._brackets(source))
            phones, oov = self.g2p._from_marked(accentuated)
            if oov:
                raise ValueError(f"Русский G2P Kokoro вернул неизвестные знаки: {sorted(oov)}")
            metadata = {**self.g2p_metadata, "accentuated_text": accentuated}

        invalid = sorted({char for char in phones if char not in self.model.vocab})
        if invalid:
            raise ValueError(f"В словаре Kokoro RU нет знаков: {invalid}")
        limit = min(self.model.context_length - 2, len(self.voice))
        if not 0 < len(phones) <= limit:
            raise ValueError(f"Kokoro RU: нужно от 1 до {limit} токенов, получено {len(phones)}")
        token_ids = [0, *(self.model.vocab[char] for char in phones), 0]
        metadata.update(model_phones=phones, token_ids=token_ids, voice_row=len(phones) - 1)
        return phones, metadata

    @torch.inference_mode()
    def synthesize(self, prepared, metadata, control, seed):
        if control.span is not None:
            raise ValueError("В прототипе Kokoro RU диапазоны элементов не поддерживаются")
        speed = 1.0 / control.factor if control.kind == "duration" else 1.0
        internal = {"speed": speed, "decoder_override": None}
        hook = None

        if control.kind in {"pitch", "energy"}:
            def edit_decoder_input(module, args):
                features, f0, n, style = args
                if control.kind == "pitch":
                    internal["decoder_override"] = {"f0_multiplier": control.factor}
                    f0 = f0 * control.factor
                else:
                    delta = math.log(control.factor)
                    internal["decoder_override"] = {"n_log_norm_offset": delta}
                    n = n + delta
                return features, f0, n, style

            hook = self.model.decoder.register_forward_pre_hook(edit_decoder_input)
        try:
            torch.manual_seed(seed)
            result = self.model(prepared, self.voice[metadata["voice_row"]], speed, return_output=True)
        finally:
            if hook is not None:
                hook.remove()
        internal["duration_frames"] = result.pred_dur.tolist()
        return result.audio.numpy(), internal
