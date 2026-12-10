"""Подготовка метаданных для ЛР4: metadata_phones_gt.csv и metadata_phones.csv.

Формат: id|text|phones
Где phones — пробельно-разделённые фонемы с токенами <SIL>.

Запуск: python prepare_metadata_for_lab4.py
"""
import csv
import unicodedata
from collections import defaultdict

import pandas as pd

from g2p import G2P, build_lexicon, load_tokens, load_mfa_dict

SIL = '<SIL>'


def group_by_sentence(tokens: pd.DataFrame) -> dict[str, list[dict]]:
    """Группирует токены по id предложения, сортируя внутри по token_id."""
    sentences = defaultdict(list)
    for _, row in tokens.iterrows():
        sentences[row['id']].append({
            'token': row['token'],
            'phones': row['phones'],
            'token_id': row['token_id'],
        })
    # Сортируем внутри каждого предложения
    for sid in sentences:
        sentences[sid].sort(key=lambda x: x['token_id'])
    return sentences


def write_metadata(path: str, sentences: dict, get_phones):
    """Пишет файл формата id|text|phones."""
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, delimiter='|')
        for sid in sorted(sentences.keys()):
            items = sentences[sid]
            text = ' '.join(item['token'] for item in items if item['token'] != SIL)
            phones_parts = []
            for item in items:
                if item['token'] == SIL:
                    phones_parts.append(SIL)
                else:
                    phones_parts.extend(get_phones(item))
            phones_str = ' '.join(phones_parts)
            writer.writerow([str(sid), text, phones_str])
    print(f'  {path}: {len(sentences)} предложений')


def main():
    print('Читаю tokens_phones_sil.csv ...')
    tokens = pd.read_csv('data/tokens_phones_sil.csv', sep='|', quoting=csv.QUOTE_NONE)
    tokens['token'] = tokens.token.astype(str).map(lambda s: unicodedata.normalize('NFC', s))
    tokens['phones'] = tokens.phones.fillna('').astype(str)
    print(f'  {len(tokens)} строк, {tokens.id.nunique()} предложений')

    # Группируем по предложениям
    sentences = group_by_sentence(tokens)

    # --- 1. Эталонная разметка (GT) ---
    print('\n[1/2] Создаю metadata_phones_gt.csv (эталонные фонемы) ...')
    def gt_phones(item):
        return item['phones'].split()
    
    write_metadata('../../data/metadata_phones_gt.csv', sentences, gt_phones)

    # --- 2. Предсказанная разметка (через G2P) ---
    print('\n[2/2] Создаю metadata_phones.csv (предсказанные фонемы) ...')
    all_tokens = pd.read_csv('data/tokens_phones.csv', sep='|', quoting=csv.QUOTE_NONE)
    all_tokens['token'] = all_tokens.token.astype(str).map(lambda s: unicodedata.normalize('NFC', s))
    train = all_tokens[all_tokens.set == 'train']
    lexicon = build_lexicon(train)
    mfa = load_mfa_dict()
    g2p = G2P(lexicon, mfa)

    def predicted_phones(item):
        result = g2p.transcribe([item['token']])[0]
        return result

    write_metadata('../../data/metadata_phones.csv', sentences, predicted_phones)

    print('\nГотово! Файлы:')
    print('  ../../data/metadata_phones_gt.csv')
    print('  ../../data/metadata_phones.csv')


if __name__ == '__main__':
    main()
