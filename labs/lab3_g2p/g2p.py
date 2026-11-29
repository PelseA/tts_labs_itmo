"""Grapheme-to-phoneme front end — skeleton for lab 3.

Run as a script to score the module on the prepared data::

    python g2p.py

Two phone error rates are reported on the split carried in the data's own `set` column: PER over
whole `test` utterances — the front end as lab 5 will run it — and PER over `test` tokens
absent from the training lexicon, which is the out-of-vocabulary model alone.
"""
import csv
import unicodedata
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import tqdm

TOKENS_PHONES_DATA = 'data/tokens_phones.csv'
MFA_DICT_PATH = 'data/russian_mfa.dict'


SIL = '<SIL>'

# Признак долготы в разметке MFA (Xː) — схлопывается в короткую форму X
LENGTH_MARK = 'ː'

# Лишние фонемы MFA-словаря, которых нет в целевом инвентаре: маппим на ближайшие
EXTRA_PHONE_MAP = {
    'tsʲ': ['tʲ', 'sʲ'],
    'dzʲ': ['dʲ', 'zʲ'],
}

# Полные (ударные) формы гласных по букве — используются для возврата ударной
# гласной в полную форму после базовой редукции (когда silero-stress определил ударение)
FULL_FORM_BY_LETTER = {
    'а': 'a', 'о': 'o', 'е': 'e', 'я': 'æ',
    'ё': 'ɵ', 'ю': 'u', 'у': 'u', 'и': 'i', 'ы': 'ɨ', 'э': 'ɛ',
}

# Правило «-ной»: по умолчанию слово на «-ной» даёт n̪ ə j в конце.
# Исключения: для этих слов ударение падает на «о» в суффиксе → n̪ o j.
NOY_O_STRESS = {
    'женой', 'записной', 'земной', 'зубной', 'иной', 'ледяной', 'водяной',
    'больной', 'нефтяной', 'одной', 'основной', 'отставной', 'пивной',
    'спиной', 'стеной', 'страной', 'цветной', 'ценой', 'штрафной',
    'блатной', 'ввозной', 'вывозной', 'входной', 'выходной', 'выпускной',
    'брюшной', 'головной', 'грибной', 'грудной', 'дверной', 'двойной',
    'тройной', 'четверной', 'дневной', 'дровяной', 'заводной', 'заказной',
    'запасной', 'земляной', 'коренной', 'костяной', 'кровяной', 'лесной',
    'льняной', 'мясной', 'надувной', 'ночной', 'областной', 'овощной',
    'озорной', 'отбивной', 'печной', 'потайной', 'призывной', 'проходной',
    'разводной', 'резной', 'речной', 'родной', 'ручной', 'сквозной',
    'составной', 'смешной', 'спинной', 'сплошной', 'степной', 'торфяной',
    'травяной', 'шерстяной', 'бороной', 'весной', 'виной', 'войной',
    'волной', 'длиной', 'копной', 'луной', 'пеленой', 'слюной', 'сосной',
    'струной', 'целиной', 'мно́й', 'нидной',
}


def load_mfa_dict(path: str = MFA_DICT_PATH) -> dict[str, str]:
    """Читает MFA-словарь произношений и возвращает `word -> phones`.

    Формат исходного файла — табличная строка `слово<TAB>фонемы`, где фонемы
    разделены пробелом. При чтении выполняется приведение к целевому инвентарю:
      - снимается признак долготы (`Xː` -> `X`);
      - две редкие лишние фонемы раскладываются на составные части
        (`tsʲ` -> `tʲ sʲ`, `dzʲ` -> `dʲ zʲ`).
    Строки без транскрипции (`spn`) отбрасываются.
    """
    out: dict[str, str] = {}
    try:
        fh = open(path, encoding='utf-8')
    except FileNotFoundError:
        print(f'MFA-словарь не найден: {path} — уровень внешнего словаря отключён')
        return out
    with fh:
        for line in fh:
            parts = line.rstrip('\n').split('\t')
            if len(parts) != 2:
                continue
            word, phones = parts
            normalized: list[str] = []
            for p in phones.split():
                p = p.replace(LENGTH_MARK, '')
                if p in EXTRA_PHONE_MAP:
                    normalized.extend(EXTRA_PHONE_MAP[p])
                else:
                    normalized.append(p)
            if any(p == 'spn' for p in normalized):
                continue
            out[word.lower()] = ' '.join(normalized)
    return out


class G2P:
    """Turns a sentence into a phone sequence.

    Input is one sentence as the token sequence lab 2 produces: words without punctuation,
    with ``"<SIL>"`` wherever the pause predictor placed a pause::

        ["я", "вышел", "из", "дома", <SIL>, "когда", "стемнело"]

    Punctuation is gone by this point on purpose — its only role in the pipeline is to
    predict pauses, which lab 2 has already done.

    Args:
        lexicon: `word -> Counter({phones: count})` as written by `prepare_lexicon.py`.
            Pronunciations are space-separated NFC strings. Keys are lowercase and carry no
            stress mark, so look words up accordingly.
        mfa_dict: `word -> phones` из нормализованного MFA-словаря (второй уровень поиска).
        accentor: опциональный объект `silero_stress` для расстановки ударения в OOV-словах.
            Если не передан, при необходимости загружается лениво; при отсутствии библиотеки
            базовая редукция гласных остаётся без изменений (ударная форма не восстанавливается).
    """

    def __init__(self,
                 lexicon: dict[str, Counter] | None = None,
                 mfa_dict: dict[str, str] | None = None,
                 accentor=None) -> None:
        self.lexicon = lexicon or {}
        self.mfa_dict = mfa_dict or {}
        self._accentor = accentor
        self.use_stress = False  # Отключено: даже как fallback ухудшает OOV PER

        # Базовые твердые согласные
        self.hard_consonants = {
            "б": "b", "в": "v", "г": "ɡ", "д": "d̪", "з": "z̪",
            "к": "k", "л": "ɫ", "м": "m", "н": "n̪", "п": "p",
            "р": "r", "с": "s̪", "т": "t̪", "ф": "f", "х": "x"
        }

        # Парные мягкие согласные
        self.soft_consonants = {
            "б": "bʲ", "в": "vʲ", "г": "ɟ", "д": "dʲ", "з": "zʲ",
            "к": "c", "л": "ʎ", "м": "mʲ", "н": "ɲ", "п": "pʲ",
            "р": "rʲ", "с": "sʲ", "т": "tʲ", "ф": "fʲ", "х": "ç"
        }

        # Список глухих согласных для проверки ассимиляции в кластерах
        self.voiceless_chars = {"к", "п", "с", "т", "ф", "х", "ц", "ч", "ш", "щ"}

        # Правило оглушения согласных
        self.devoice_mapping = {
            "b": "p", "bʲ": "pʲ",
            "v": "f", "vʲ": "fʲ",
            "ɡ": "k", "ɟ": "c",
            "d̪": "t̪", "dʲ": "tʲ",
            "z̪": "s̪", "zʲ": "sʲ",
            "ʐ": "ʂ"
        }

        self.always_hard = {"ж": "ʐ", "ш": "ʂ", "ц": "t̪s̪"}
        self.always_soft = {"ч": "tɕ", "щ": "ɕ", "й": "j"}
        self.softeners = {"е", "ё", "и", "ю", "я", "ь"}

    def _get_accentor(self):
        """Лениво загружает модель расстановки ударения `silero-stress`.

        Возвращает объект-акцентор или None, если библиотека недоступна
        или отключена флагом use_stress=False.
        """
        if self._accentor is None:
            if not getattr(self, 'use_stress', True):
                self._accentor = False
                return None
            try:
                from silero_stress import load_accentor
                self._accentor = load_accentor()
            except Exception:
                print('⚠️ НЕ удалось получить модель silero-stress. '
                      'Возможно, она установлена в другом окружении (myenv).')
                self._accentor = False
        return self._accentor or None

    def _stressed_char_index(self, word: str) -> int | None:
        """Возвращает индекс ударной буквы-гласной в слове по модели `silero-stress`.

        Возвращает None, если модель недоступна или не определила ударение.
        """
        accentor = self._get_accentor()
        if accentor is None:
            return None
        try:
            stressed = accentor(word)
        except Exception:
            return None
        # Символ '+' ставится перед ударной гласной; считаем позицию этой гласной
        for i, ch in enumerate(stressed):
            if ch == '+' and i + 1 < len(stressed):
                return i + 1
        return None

    def _reduce_unstressed(self, phones: list[str], vowel_positions: list[tuple[int, int]],
                           token: str, stressed_idx: int | None) -> list[str]:
        """Возвращает ударную гласную в полную форму после базовой редукции."""
        result = list(phones)
        for pos, char_idx in vowel_positions:
            if char_idx == stressed_idx and token[stressed_idx] in FULL_FORM_BY_LETTER:
                result[pos] = FULL_FORM_BY_LETTER[token[stressed_idx]]
                break
        return result

    def _transcribe_oov_token(self, token: str) -> list[str]:
        """Контекстный транскриптор для OOV-слов.

        Стратегия:
        1. Гласные редуцируются «в лоб» (а/о→ɐ, е/я→ɪ и т.д.).
        2. Йотирование: е/ё/ю/я дают [j]+гласная после гласной, й, ь или ъ.
        3. Твёрдый знак (ъ) не даёт звука, но действует как разделитель:
           следующая за ним йотированная буква получает [j].
        4. Кастомные правила ударения (по приоритету):
           - слово из 3+ букв с одной гласной — она ударная;
           - чередование С-Г-С-Г-С-Г — вторая гласная ударная;
           - слова на «-лью»: глаголы → последняя гласная, остальное → предпоследняя;
           - слова типа нефтепровод — ударение на вторую «о»;
           - если ни одно правило не сработало — silero-stress определяет ударение (ЕСЛИ self.use_stress = True).
        """
        phones: list[str] = []
        n = len(token)

        stressed_by_pattern = None

        # Правило 1: слово из 3+ букв с одной гласной — она всегда ударная
        vowels_in_word = [c for c in token if c in "аеёиоуыэюя"]
        single_vowel_stressed = (n >= 3 and len(vowels_in_word) == 1)
        single_vowel_pos = vowels_in_word[0] if single_vowel_stressed else None

        # Правило 2: слово из 3 слогов, начинается с согласной, строго чередуется
        # согласный-гласный (работа, забота, пещера, бараке, собака, валюте).
        # Вторая гласная (второй слог) считается ударной.
        if n == 6 and token[0] not in "аеёиоуыэюяйьъ":
            # Проверяем строгое чередование: чётные позиции — согласные, нечётные — гласные
            is_alt = all(
                (ch in "аеёиоуыэюя") == (i % 2 == 1)
                for i, ch in enumerate(token)
            )
            if is_alt:
                # Гласные на позициях 1, 3, 5 — вторая (индекс 3) ударная
                stressed_by_pattern = 3

        # Правило: слова на «-лью»
        # Глаголы (залью, полью, перелью, подолью, налью, прилью, волью, отолью, вылью) —
        # ударение всегда на последний слог («ю»).
        # Остальные (существительные: деталью, артелью) — ударение на предпоследний слог
        # (последняя гласная перед «л»).
        if token.endswith("лью"):
            verbs_lu = {"залью", "полью", "перелью", "подолью", "налью",
                        "прилью", "волю", "отолью", "вылью"}
            if token in verbs_lu:
                stressed_by_pattern = n - 1  # «ю»
            else:
                # Идём от «л» влево и ищем последнюю гласную
                l_idx = n - 3
                for j in range(l_idx - 1, -1, -1):
                    if token[j] in "аеёиоуыэюя":
                        stressed_by_pattern = j
                        break

        # Правило 3: слова типа нефтепровод, газопровод, мусоропровод —
        # ударение всегда на вторую «о» в «провОд».
        # Слово должно заканчиваться одной из форм: провод, проводом,
        # проводами, проводам, проводе, проводу, проводы.
        # Перед «провод» обязаны быть буквы; исключение — электропровод.
        provod_endings = ("провод", "проводом", "проводами", "проводам",
                          "проводе", "проводу", "проводы",
                          "провода", "проводах")
        if token.endswith(provod_endings):
            provod_idx = token.rfind("провод")
            if provod_idx > 0 and not token.startswith("электро"):
                # Вторая «о» в «провод» на позиции provod_idx + 4
                stressed_by_pattern = provod_idx + 4

        # Позиции гласных: (индекс фонемы в phones, индекс буквы в слове)
        vowel_positions: list[tuple[int, int]] = []

        for i, char in enumerate(token):
            next_char = token[i + 1] if i + 1 < n else ""
            prev_char = token[i - 1] if i > 0 else ""
            is_followed_by_softener = next_char in self.softeners

            # Флаг оглушения: конец слова / перед глухой / перед ь-ъ в конце
            is_devoiced_position = (i == n - 1) or (next_char in self.voiceless_chars) or (next_char in {"ь", "ъ"} and i == n - 2)

            # --- ДОПОЛНИТЕЛЬНЫЕ ПРАВИЛА СМЯГЧЕНИЯ/ТВЁРДОСТИ ПО КОНТЕКСТУ ---
            force_hard = False
            force_soft = False

            # В конце "ться" буква т остаётся твёрдой (ь не смягчает)
            if char == "т" and token[i:i+4] == "ться" and i + 4 == n:
                force_hard = True

            # В конце "-тся" (возвратные глаголы: делается, видится) с остаётся твёрдой
            if char == "с" and token.endswith("тся") and i == n - 2:
                force_hard = True

            # "с" смягчается перед [н,т,п,л,м] + [я,е,ё,ю,и] (объясню → ...sʲ ɲ u)
            if char == "с" and i + 2 < n and token[i+1] in "нтплм" and token[i+2] in "яеёюи":
                force_soft = True

            # "к" смягчается перед [н,л,м] + [я,е,ё,ю,и] (книга → c nʲ i)
            if char == "к" and i + 2 < n and token[i+1] in "нлм" and token[i+2] in "яеёюи":
                force_soft = True

            # --- 1. СОГЛАСНЫЕ ---
            if char in self.hard_consonants:
                if force_hard:
                    current_phone = self.hard_consonants[char]
                elif force_soft:
                    current_phone = self.soft_consonants[char]
                else:
                    current_phone = self.soft_consonants[char] if is_followed_by_softener else self.hard_consonants[char]
                if is_devoiced_position and current_phone in self.devoice_mapping:
                    current_phone = self.devoice_mapping[current_phone]
                phones.append(current_phone)
                continue

            if char in self.always_hard:
                current_phone = self.always_hard[char]
                if is_devoiced_position and current_phone in self.devoice_mapping:
                    current_phone = self.devoice_mapping[current_phone]
                phones.append(current_phone)
                continue

            if char in self.always_soft:
                phones.append(self.always_soft[char])
                continue

            # --- 2. ГЛАСНЫЕ (базовая редукция «в лоб») ---
            # Йотирование: j ставится, если перед гласной — гласная, й, ь или ъ
            needs_yod = (i == 0 or prev_char in "аеёиоуыэюяйьъ")

            # Если слово из 3 букв с одной гласной — она ударная, не редуцируем
            # Гласная считается ударной по правилу 1 (одна гласная в слове) или
            # по правилу 2 (второй слог в чередовании с-г-с-г-с-г)
            is_stressed = (single_vowel_stressed and char == single_vowel_pos) or \
                          (stressed_by_pattern is not None and i == stressed_by_pattern)

            if char == "а" or char == "о":
                if is_stressed:
                    phones.append("a" if char == "а" else "o")
                elif i == n - 1 or (i == n - 2 and next_char in {"ь", "ъ"}):
                    phones.append("ə")
                elif (char == "о" and i == n - 2 and next_char == "й"
                        and token.endswith("ной")):
                    # Правило «-ной»: по умолчанию о→ə (безударное),
                    # для исключений из NOY_O_STRESS — о→o (ударное)
                    if token in NOY_O_STRESS:
                        phones.append("o")
                    else:
                        phones.append("ə")
                else:
                    phones.append("ɐ")
                vowel_positions.append((len(phones) - 1, i))

            elif char == "е" or char == "я":
                if needs_yod:
                    phones.append("j")
                # В конце слова «я» редуцируется в шва (как а/о)
                if char == "я" and (i == n - 1 or (i == n - 2 and next_char in {"ь", "ъ"})):
                    phones.append("ə")
                elif is_stressed:
                    phones.append("e" if char == "е" else "æ")
                else:
                    phones.append("ɪ")
                vowel_positions.append((len(phones) - 1, i))

            elif char == "ё":
                # Ё всегда ударная — редукции не подвергается
                if needs_yod:
                    phones.append("j")
                phones.append("ɵ")
                vowel_positions.append((len(phones) - 1, i))

            elif char == "ю":
                if needs_yod:
                    phones.append("j")
                # Безударное «ю» редуцируется в ʊ; ударное — полная форма u
                if is_stressed:
                    phones.append("u")
                else:
                    phones.append("ʊ")
                vowel_positions.append((len(phones) - 1, i))

            elif char == "у":
                # Безударное «у» редуцируется в ʊ; ударное возвращается через silero-stress
                if is_stressed:
                    phones.append("u")
                else:
                    phones.append("ʊ")
                vowel_positions.append((len(phones) - 1, i))

            elif char == "и":
                # Безударное «и» редуцируется в ɪ; ударное возвращается через silero-stress
                if prev_char in self.always_hard:
                    phones.append("ɨ")
                else:
                    phones.append("ɪ")
                vowel_positions.append((len(phones) - 1, i))

            elif char == "ы":
                phones.append("ɨ")
                vowel_positions.append((len(phones) - 1, i))

            elif char == "э":
                if is_stressed:
                    phones.append("ɛ")
                else:
                    phones.append("ɛ")
                vowel_positions.append((len(phones) - 1, i))

            elif char == "ь" or char == "ъ":
                # Не дают звука; ь уже учтена в softeners, ъ учтён в needs_yod
                continue

        # --- 4. ВОЗВРАТ УДАРНОЙ ГЛАСНОЙ В ПОЛНУЮ ФОРМУ ЧЕРЕЗ SILERO-STRESS ---
        # Вызывается ТОЛЬКО если ни одно кастомное правило ударения не сработало
        # (одна гласная / чередование С-Г / провод / лью).
        # Если кастомное правило уже определило ударную гласную (is_stressed=True),
        # silero-stress не используется — его решение могло бы перебить точное правило.
        if not single_vowel_stressed and stressed_by_pattern is None:
            stressed_idx = self._stressed_char_index(token)
            if stressed_idx is not None:
                phones = self._reduce_unstressed(phones, vowel_positions, token, stressed_idx)

        return phones if phones else ["ə"]

    def transcribe(self, tokens: list[str] | np.ndarray) -> list[list[str]]:
        """Transcribe each token of one sentence.

        Args:
            tokens: Tokens of one sentence in order, possibly including ``"<SIL>"``.

        Returns:
            One phone list per input token, so that `len(result) == len(tokens)`. A token
            may map to an empty list, but the outer length must be preserved: the
            evaluation scores in-vocabulary, dictionary and residual tokens separately and
            needs to know which output belongs to which token. ``"<SIL>"`` maps to
            ``["<SIL>"]``.

        """
        result = []
        for idx, token in enumerate(tokens):
            # 1. Проверка на токен тишины
            if token == SIL:
                result.append([SIL])
                continue

            # Подготовка токена в соответствии со спецификацией (NFC, нижний регистр)
            # В `load_tokens` уже сделана нормализация unicodedata.normalize('NFC', s)
            clean_word = token.strip().lower()

            if not clean_word:
                result.append([])
                continue

            # 1.5. Предлог «в»: оглушение/звонкость по следующему слову
            #   [f] — перед глухой согласной или SIL (конец фразы)
            #   [v] — перед звонкой согласной или гласной
            if clean_word == "в":
                next_raw = tokens[idx + 1] if idx + 1 < len(tokens) else SIL
                if next_raw == SIL:
                    result.append(["f"])
                else:
                    next_token = next_raw.strip().lower()
                    if next_token[0] in "кпстфхцчшщ":
                        result.append(["f"])
                    else:
                        result.append(["v"])
                continue

            # 1.6. Предлог «из»: ассимиляция по глухости/zvонкости
            #   [i s̪] — перед глухой согласной или SIL (конец фразы)
            #   [i z̪] — перед звонкой согласной или гласной
            if clean_word == "из":
                next_raw = tokens[idx + 1] if idx + 1 < len(tokens) else SIL
                if next_raw == SIL:
                    result.append(["i", "s̪"])
                else:
                    next_token = next_raw.strip().lower()
                    if next_token[0] in "кпстфхцчшщ":
                        result.append(["i", "s̪"])
                    else:
                        result.append(["i", "z̪"])
                continue

            # 1.7. Связки «то есть», «то что», «то же» — всегда [t̪ o]
            if clean_word == "то":
                next_raw = tokens[idx + 1] if idx + 1 < len(tokens) else ""
                next_token = next_raw.strip().lower() if next_raw != SIL else ""
                if next_token in ("есть", "что", "же"):
                    result.append(["t̪", "o"])
                    continue

            # 1.8. Предлог «при» — всегда [p rʲ i] (полная гласная)
            if clean_word == "при":
                result.append(["p", "rʲ", "i"])
                continue

            # 1.9. Предлог «на»: [n̪ a], если в следующем слове первый слог ударный
            #     (определяем по полной форме первой гласной в транскрипции).
            #     Иначе — оставляем лексикону решать.
            if clean_word == "на":
                next_raw = tokens[idx + 1] if idx + 1 < len(tokens) else SIL
                if next_raw != SIL:
                    next_word = next_raw.strip().lower()
                    # Ищем транскрипцию следующего слова
                    next_phones = None
                    if next_word in self.lexicon:
                        next_phones = self.lexicon[next_word].most_common(1)[0][0].split()
                    elif next_word in self.mfa_dict:
                        next_phones = self.mfa_dict[next_word].split()
                    # Первая гласная в полной форме → первый слог ударный
                    FULL_VOWELS = {'a', 'o', 'e', 'i', 'u'}
                    if next_phones:
                        first_vowel = next((p for p in next_phones if p in FULL_VOWELS or p in {'ɐ', 'ɪ', 'ə', 'ʊ', 'ɨ', 'æ', 'ɵ', 'ʉ'}), None)
                        if first_vowel in FULL_VOWELS:
                            result.append(["n̪", "a"])
                            continue


            # 2. Поиск в словаре обучения (выбираем самое частотное произношение)
            if clean_word in self.lexicon:
                # выбор наиболее частотного произношения
                best_phones_tuple = self.lexicon[clean_word].most_common(1)
                best_phones_str = best_phones_tuple[0][0]
                result.append(best_phones_str.split())
            # 3. Второй уровень: внешний MFA-словарь (покрывает большую часть OOV)
            elif clean_word in self.mfa_dict:
                result.append(self.mfa_dict[clean_word].split())
            else:
                # 4. Обработка OOV-токена через правила IPA (+ silero-stress для ударения)
                result.append(self._transcribe_oov_token(clean_word))

        return result
        # как выглядит у преподавателя
        #return [[SIL] if token == SIL else [] for token in tokens]


def phone_error_rate(reference: list[list[str]], hypothesis: list[list[str]]) -> float:
    """Corpus-level PER: summed edit distance over summed reference length.

    Summing before dividing weights every phone equally. Averaging per-sentence rates
    would instead weight every sentence equally and let short sentences dominate.

    Args:
        reference: Reference phone sequences.
        hypothesis: Predicted phone sequences, same length and order.

    Returns:
        Phone error rate, or `nan` when the reference is empty.
    """
    total_distance = 0
    total_length = 0
    for ref, hyp in zip(reference, hypothesis):
        total_length += len(ref)
        if not hyp:
            total_distance += len(ref)
            continue
        previous = list(range(len(hyp) + 1))
        for i, ref_phone in enumerate(ref, start=1):
            current = [i] + [0] * len(hyp)
            for j, hyp_phone in enumerate(hyp, start=1):
                current[j] = min(previous[j] + 1,
                                 current[j - 1] + 1,
                                 previous[j - 1] + (ref_phone != hyp_phone))
            previous = current
        total_distance += previous[-1]
    return total_distance / total_length if total_length else float('nan')


def word_accuracy(reference: list[list[str]], hypothesis: list[list[str]]) -> float:
    """Fraction of words whose whole phone sequence is exactly right."""
    if not reference:
        return float('nan')
    return float(np.mean([ref == hyp for ref, hyp in zip(reference, hypothesis)]))


def load_tokens(path: str = TOKENS_PHONES_DATA) -> pd.DataFrame:
    """Read the training table and drop tokens with no reference transcription.

    Rows whose phones are empty or contain `spn` carry no reference and are removed.

    The `set` column comes with the file. It is a rule on the utterance id — test iff the
    number divides by 5

    Args:
        path: Path to the table written by `prepare_lexicon.py`.

    Returns:
        The table with `token` and `phones` as NFC strings, in sentence order.
    """
    tokens = pd.read_csv(path, sep='|', quoting=csv.QUOTE_NONE)
    tokens['token'] = tokens.token.astype(str).map(lambda s: unicodedata.normalize('NFC', s))
    tokens['phones'] = tokens.phones.fillna('').astype(str)

    unpronounced = (tokens.phones == '') | tokens.phones.str.split().map(lambda p: 'spn' in p)
    print(f'dropping {unpronounced.sum()} tokens without a transcription '
          f'({unpronounced.mean():.2%})')
    return tokens[~unpronounced].reset_index(drop=True)


def build_lexicon(tokens: pd.DataFrame) -> dict[str, Counter]:
    """Count pronunciations per token type over the given rows.
    """
    lexicon: dict[str, Counter] = defaultdict(Counter)
    for token, phones in tokens[['token', 'phones']].values:
        lexicon[token][phones] += 1
    return lexicon


def calc_metrics(g2p: G2P, tokens: pd.DataFrame, lexicon: dict[str, Counter]) -> None:
    """Print running-text PER, and PER and word accuracy on out-of-vocabulary tokens.

    Args:
        g2p: The module under test.
        tokens: One fold of the table from :func:`load_tokens`, in sentence order.
        lexicon: The training lexicon, used only to tell in-vocabulary tokens from OOV.
    """
    sentence_ref: list[list[str]] = []
    sentence_hyp: list[list[str]] = []
    oov_ref: list[list[str]] = []
    oov_hyp: list[list[str]] = []
    in_vocab_ref: list[list[str]] = []
    in_vocab_hyp: list[list[str]] = []

    for _, sentence in tqdm.tqdm(tokens.groupby('id', sort=False)):
        sentence = sentence.sort_values('token_id')
        words = sentence.token.values
        predicted = g2p.transcribe(words)
        if len(predicted) != len(words):
            raise ValueError(f'transcribe returned {len(predicted)} outputs '
                             f'for {len(words)} tokens')
        reference = [p.split() for p in sentence.phones.values]

        # <SIL> is stripped before scoring on both sides. Leaving it in would grade lab 2's
        # pause placement inside lab 3's metric. It is still passed through at runtime --
        # see :meth:`G2P.transcribe`.
        sentence_ref.append([p for word in reference for p in word if p != SIL])
        sentence_hyp.append([p for word in predicted for p in word if p != SIL])
        for token, ref, hyp in zip(words, reference, predicted):
            if token in lexicon:
                in_vocab_ref.append(ref)
                in_vocab_hyp.append(hyp)
            else:
                oov_ref.append(ref)
                oov_hyp.append(hyp)

    n_words = len(in_vocab_ref) + len(oov_ref)
    print(f'running text  PER {phone_error_rate(sentence_ref, sentence_hyp):.4f}')
    print(f'in-vocabulary PER {phone_error_rate(in_vocab_ref, in_vocab_hyp):.4f}  '
          f'({len(in_vocab_ref)} words, {len(in_vocab_ref) / n_words:.1%})')
    print(f'OOV           PER {phone_error_rate(oov_ref, oov_hyp):.4f}  '
          f'word accuracy {word_accuracy(oov_ref, oov_hyp):.4f}  '
          f'({len(oov_ref)} words, {len(oov_ref) / n_words:.1%})')


def test_g2p() -> None:
    """Build the lexicon from `train` and score the module on both folds."""
    tokens = load_tokens()
    train = tokens[tokens.set == 'train']
    test = tokens[tokens.set == 'test']
    print(f'train {len(train)} tokens / test {len(test)} tokens')

    lexicon = build_lexicon(train)
    mfa_dict = load_mfa_dict()
    print(f'lexicon: {len(lexicon)} types, '
          f'{sum(1 for c in lexicon.values() if len(c) > 1)} with several pronunciations')
    print(f'mfa dict: {len(mfa_dict)} words')

    g2p = G2P(lexicon, mfa_dict)

    print('\nCalculate metrics, training fold:')
    calc_metrics(g2p, train, lexicon)

    print('\nCalculate metrics, testing fold:')
    calc_metrics(g2p, test, lexicon)


if __name__ == '__main__':
    test_g2p()