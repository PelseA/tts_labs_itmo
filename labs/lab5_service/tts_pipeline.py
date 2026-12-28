"""The full text-to-speech pipeline — lab 5.

Assembles labs 1–4 plus a pretrained vocoder into one callable::

    pipeline = TTSPipeline(run_dir='../lab4_acoustic/runs/baseline')
    wav, timings = pipeline('Здравствуйте, ваш заказ готов.')

The back half — acoustic model and vocoder — is provided and works. The four hooks marked
`TODO` are where your own modules from labs 1–3 plug in.

Stage order::

    text
      → normalize()        lab 1
      → tokenize()         lab 2
      → insert_pauses()    lab 2, emits <SIL>
      → to_phones()        lab 3, <SIL> passes through
      → " ".join()
      → mel()              lab 4
      → vocode()           HiFi-GAN
    audio

Pause control markup is **optional** — extra task 1. :func:`strip_markup` is here for it,
but the required path never calls it.
"""
import json
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LABS_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LABS_ROOT / 'lab1_text'))
sys.path.insert(0, str(LABS_ROOT / 'lab2_pauses'))
sys.path.insert(0, str(LABS_ROOT / 'lab3_g2p'))

from text_normalizer import TextNormalizer
from pause_predictor import PausePredictor
from g2p import G2P, build_lexicon, load_tokens, load_mfa_dict

SIL = '<SIL>'
SAMPLE_RATE = 22050
VOCODER_SOURCE = 'speechbrain/tts-hifigan-libritts-22050Hz'

MARKUP_RE = re.compile(r'<pause\s+type\s*=\s*"(normal|none)"\s*/?>')
FORCE, SUPPRESS = 'normal', 'none'

STRIP_PUNCT_RE = re.compile(r'[^\w\-а-яёА-ЯЁ]', re.UNICODE)
CYRILLIC_WORD_RE = re.compile(r'^[а-яё]+$')


@dataclass
class Timings:
    """Wall clock per stage, and the real-time factor of the whole call."""
    stages: dict[str, float] = field(default_factory=dict)
    audio_seconds: float = 0.0

    @property
    def total(self) -> float:
        return sum(self.stages.values())

    @property
    def rtf(self) -> float:
        return self.total / self.audio_seconds if self.audio_seconds else float('inf')

    def report(self) -> str:
        lines = [f'  {name:14s} {t * 1000:8.1f} ms  {t / max(self.total, 1e-9):5.1%}'
                 for name, t in self.stages.items()]
        lines.append(f'  {"total":14s} {self.total * 1000:8.1f} ms for '
                     f'{self.audio_seconds:.2f} s of audio  ->  RTF {self.rtf:.3f}')
        return '\n'.join(lines)


def strip_markup(text: str) -> tuple[str, dict[int, str]]:
    """Pull pause-control tags out of the text."""
    requests: dict[int, str] = {}
    out: list[str] = []
    cursor = 0
    for match in MARKUP_RE.finditer(text):
        out.append(text[cursor:match.start()])
        n_words = len(re.findall(r'\w+', ''.join(out)))
        if n_words:
            requests[n_words - 1] = match.group(1)
        out.append(' ')
        cursor = match.end()
    out.append(text[cursor:])
    return ''.join(out), requests


def lookup_key(word: str) -> str:
    """The form to look a word up by: NFC, lowercase, no combining acute."""
    word = unicodedata.normalize('NFC', word).lower()
    return unicodedata.normalize('NFC',
                                 ''.join(c for c in unicodedata.normalize('NFD', word)
                                         if c != '\u0301'))


class TTSPipeline:
    """Text in, waveform out."""

    def __init__(self, run_dir: str | Path, device: str = 'cuda',
                 vocoder_source: str = VOCODER_SOURCE) -> None:
        import torch
        from speechbrain.inference.vocoders import HIFIGAN
        from TTS.config import load_config
        from TTS.tts.configs.shared_configs import CharactersConfig
        from TTS.tts.models.forward_tts import ForwardTTS
        from TTS.tts.utils.text.tokenizer import TTSTokenizer
        from TTS.utils.audio import AudioProcessor

        self.device = device
        run_dir = Path(run_dir)
        config_path = next(run_dir.rglob('config.json'))
        checkpoint = sorted(run_dir.rglob('best_model*.pth'))[-1]

        self.normalizer = TextNormalizer()
        self.pause_predictor = PausePredictor()

        tokens_csv = LABS_ROOT / 'lab3_g2p' / 'data' / 'tokens_phones.csv'
        mfa_dict_path = LABS_ROOT / 'lab3_g2p' / 'data' / 'russian_mfa.dict'
        tokens_df = load_tokens(str(tokens_csv))
        lexicon = build_lexicon(tokens_df[tokens_df.set == 'train'])
        mfa_dict = load_mfa_dict(str(mfa_dict_path))
        self.g2p = G2P(lexicon=lexicon, mfa_dict=mfa_dict)

        config = load_config(str(config_path))
        with open(config_path, encoding='utf-8') as fh:
            config.characters = CharactersConfig(**json.load(fh)['characters'])

        self.ap = AudioProcessor.init_from_config(config)
        self.tokenizer, self.config = TTSTokenizer.init_from_config(config)
        self.model = ForwardTTS(self.config, self.ap, self.tokenizer, speaker_manager=None)
        self.model.load_state_dict(torch.load(str(checkpoint), map_location='cpu')['model'])
        self.model.eval().to(device)

        self.vocoder = HIFIGAN.from_hparams(
            source=vocoder_source,
            savedir=str(run_dir / 'pretrained_vocoder'),
            run_opts={'device': device},
        )
        self.phone_set = set(self.config.characters.characters)

    # ---------------------------------------------------------------- front end (yours)
    def normalize(self, text: str) -> str:
        """Normalize the input using lab 1 TextNormalizer."""
        # Превращаем переносы строк (включая литерал \n) в паузу-запятую, если нет знака препинания
        text = text.replace('\\n', '\n')
        text = re.sub(r'([а-яёА-ЯЁa-zA-Z0-9])\s*\n+\s*', r'\1, ', text)
        text = text.replace('\n', ' ')

        text = text.replace('‹', ' ').replace('›', ' ')
        text = re.sub(r'[+=/:]+', ' ', text)
        return self.normalizer.normalize(text)


    def tokenize(self, text: str) -> list[str]:
        """Split into tokens carrying their trailing punctuation for PausePredictor."""
        raw_parts = text.split()
        tokens: list[str] = []
        for part in raw_parts:
            if not re.search(r'[A-Za-zА-Яа-яЁё0-9]', part):
                if tokens:
                    tokens[-1] += ',' if part in ('--', '—', '–') else part
                continue
            tokens.append(part)
        return tokens

    def insert_pauses(self, tokens: list[str],
                      requests: dict[int, str] | None = None) -> list[str]:
        """Return token sequence with `<SIL>` where a pause belongs + optional markup overrides."""
        if not tokens:
            return []

        is_pause, _ = self.pause_predictor.predict(tokens)
        is_pause = [bool(p) for p in is_pause]

        if requests:
            for idx, action in requests.items():
                if 0 <= idx < len(is_pause):
                    if action == FORCE:
                        is_pause[idx] = True
                    elif action == SUPPRESS:
                        is_pause[idx] = False

        out: list[str] = []
        for token, put_sil in zip(tokens, is_pause):
            out.append(token)
            if put_sil:
                out.append(SIL)
        return out

    def to_phones(self, tokens: list[str]) -> list[str]:
        """Token sequence to flat phone sequence, passing `<SIL>` through."""
        clean_words: list[str] = []
        for tok in tokens:
            if tok == SIL:
                clean_words.append(SIL)
                continue
            key = lookup_key(tok)
            key = STRIP_PUNCT_RE.sub('', key).strip('-')
            if not key:
                continue
            for sub in key.split('-'):
                sub = sub.strip()
                if sub and CYRILLIC_WORD_RE.match(sub):
                    clean_words.append(sub)

        if not clean_words:
            return []

        transcribed = self.g2p.transcribe(clean_words)

        flat_phones: list[str] = []
        for ph_list in transcribed:
            for p in ph_list:
                p_nfc = unicodedata.normalize('NFC', p)
                if p_nfc in self.phone_set:
                    flat_phones.append(p_nfc)
        return flat_phones

    def mel(self, phones: list[str]) -> np.ndarray:
        """Phone sequence to mel spectrogram `[n_mels, T]`."""
        import torch
        unknown = [p for p in phones if p not in self.phone_set]
        if unknown:
            msg = f'phones outside the inventory: {sorted(set(unknown))[:8]}'
            raise ValueError(msg)
        with torch.no_grad():
            out = self.model.synthesize(' '.join(phones), self.config, use_griffin_lim=False)
        return out['outputs']['model_outputs'][0].detach().cpu().numpy().T

    def vocode(self, mel: np.ndarray) -> np.ndarray:
        """Mel `[n_mels, T]` to waveform at 22 050 Hz."""
        import torch
        with torch.no_grad():
            wav = self.vocoder.decode_batch(torch.tensor(mel).to(self.device))
        return wav.squeeze().cpu().numpy()

    def _synthesize_chunk(self, text: str, requests: dict[int, str],
                          timings: Timings) -> np.ndarray:
        """Синтез одного предложения / чанка с накоплением таймингов по этапам."""
        def timed(name, fn, *args):
            start = time.perf_counter()
            result = fn(*args)
            timings.stages[name] = timings.stages.get(name, 0.0) + (time.perf_counter() - start)
            return result

        normalized = timed('normalize', self.normalize, text)
        tokens = timed('tokenize', self.tokenize, normalized)
        with_pauses = timed('pauses', self.insert_pauses, tokens, requests)
        phones = timed('g2p', self.to_phones, with_pauses)
        if not phones:
            return np.zeros(0, dtype=np.float32)

        mel = timed('acoustic', self.mel, phones)
        return timed('vocoder', self.vocode, mel)

    def __call__(self, text: str, markup: bool = False) -> tuple[np.ndarray, Timings]:
        """Synthesize one input (automatically splitting long multi-sentence texts)."""
        timings = Timings()

        text = unicodedata.normalize('NFC', str(text or ''))
        requests: dict[int, str] = {}
        if markup:
            start = time.perf_counter()
            text, requests = strip_markup(text)
            timings.stages['markup'] = time.perf_counter() - start
        if not text.strip():
            return np.zeros(0, dtype=np.float32), timings

        # Если тегов разметки пауз нет, делим по переносам строк \n (для стихов и списков),
        # а длинные фрагменты (> 250 символов) дополнительно делим по концам предложений и тире
        if not requests and ('\n' in text or '\\n' in text or len(text) > 250):
            text_clean = text.replace('\\n', '\n')
            lines = [line.strip() for line in text_clean.splitlines() if line.strip()]
            final_chunks: list[str] = []
            for line in lines:
                if len(line) > 250:
                    sents = [c.strip() for c in re.split(r'(?<=[.!?…])\s+', line) if c.strip()]
                    for ch in sents:
                        if len(ch) > 300:
                            final_chunks.extend([s.strip() for s in re.split(r'(?:--+|—|;)\s*', ch) if s.strip()])
                        else:
                            final_chunks.append(ch)
                else:
                    final_chunks.append(line)
        else:
            final_chunks = [text]

        wav_parts: list[np.ndarray] = []
        pause_between = np.zeros(int(0.25 * SAMPLE_RATE), dtype=np.float32)

        for idx, chunk in enumerate(final_chunks):
            chunk_req = requests if idx == 0 else {}
            chunk_wav = self._synthesize_chunk(chunk, chunk_req, timings)
            if len(chunk_wav) > 0:
                if wav_parts:
                    wav_parts.append(pause_between)
                wav_parts.append(chunk_wav)

        if not wav_parts:
            return np.zeros(0, dtype=np.float32), timings

        wav = np.concatenate(wav_parts)
        timings.audio_seconds = len(wav) / SAMPLE_RATE
        return wav, timings

    def save(self, wav: np.ndarray, path: str | Path) -> None:
        """Write a waveform with the AudioProcessor, so the sample rate matches the rest."""
        self.ap.save_wav(wav, str(path), sr=SAMPLE_RATE)
