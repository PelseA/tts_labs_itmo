"""Build the filtered RUSLAN metadata — entry point for lab 1.

Reads the corpus metadata (two columns), runs every utterance through the normalizer,
drops whatever the classifier rejects, and writes the result in LJSpeech format
(three columns)::

    000000_RUSLAN|С тревожным чувством берусь я за перо.|С тревожным чувством берусь я за перо.
                 ^ raw text                             ^ normalized text

The third column is your contribution: the original corpus does not have one. For most
rows it will equal the second, and that is expected — punctuation cleanup changes little.

Run from the lab directory::

    python preprocess_ruslan.py

    В README формулировка такая: 5. Отфильтруйте корпус

Примените полученные два класса (сначала нормализатор, потом фильтр) для того, 
чтобы очистить исходный файл с метаданными, удалив все "плохие" файлы и сохранив очищенную версию текста в новой колонке.
`id | raw text` => `id | raw text | normalized text`
**Важно!** При очистке текста основное правило -- соответствие аудио. Поэтому ни в коем случае нельзя добавлять слова, 
если их не было на аудио, или раскрывать сокращения (если диктор сказал прим. автора -- так и должно быть!)
**Результат этапа:** Нормализованный файл метаданных RUSLAN `data/metadata_RUSLAN_22200_normalized.csv`

"""

import csv

import pandas as pd

from text_filter import TextFilter
from text_normalizer import TextNormalizer

INPUT_PATH = "../../data/RUSLAN/metadata_RUSLAN_22200.csv"
OUTPUT_PATH = "../../data/metadata_RUSLAN_22200_normalized_byPelse.csv"

# quoting=csv.QUOTE_NONE is required in both directions: the corpus text contains
# « » „ “ ” ' and pandas would otherwise read them as field delimiters.
CSV_KWARGS = {"sep": "|", "quoting": csv.QUOTE_NONE}


if __name__ == "__main__":
    normalizer = TextNormalizer()
    text_filter = TextFilter()

    raw = pd.read_csv(INPUT_PATH, names=["id", "raw"], **CSV_KWARGS)

    raw["nrm"] = raw["raw"].apply(normalizer.normalize)
    clean = raw[raw["nrm"].apply(text_filter.filter) == 1]

    print(f"Num rows before cleaning: {len(raw)}; after cleaning: {len(clean)}")

    clean[["id", "raw", "nrm"]].to_csv(
        OUTPUT_PATH, index=False, header=False, **CSV_KWARGS
    )
