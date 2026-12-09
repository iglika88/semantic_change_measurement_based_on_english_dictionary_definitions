# Measurement of Multilingual Diachronic Semantic Change Using English-Language Dictionary Definitions

This repository accompanies the article:

> **Measurement of Multilingual Diachronic Semantic Change Using English-Language Dictionary Definitions**

It contains the scripts required to replicate the experiments described in the paper.

## Scripts

The following files implement the semantic change calculation experiments based on the English-language dictionary definitions of lemmas in pairs of dictionaries representing two stages of a language's development:

- `hebrew_experiments.py`
- `greek_experiments.py`
- `latin_french_experiments.py`
- `latin_italian_experiments.py`
- `latin_french_latin_italian_comparison.py`

Each script reproduces the experimental pipeline for one language pair.



## Hebrew False Friends Dataset

This dataset comprises 94 diachronic false-friend pairs in Biblical and Modern Hebrew. It may be used for automatic model evaluation, linguistic research and educational applications.

The pairs were identified automatically by matching unvocalised Hebrew forms across Biblical and Modern Hebrew dictionaries and calculating cosine distance between their English definitions using two transformer models ([**all-MiniLM-L6-v2**](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [**paraphrase-multilingual-MiniLM-L12-v2**](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)).

- [**hebrew_all_annotated.csv**](./hebrew_false_friends_dataset/hebrew_all_annotated.csv) — All 200 candidate pairs, including individual annotations and final adjudicated categories.
- [**hebrew_false_friends.csv**](./hebrew_false_friends_dataset/hebrew_false_friends.csv) — Final dataset of 94 false-friend pairs in CSV format.
- [**hebrew_false_friends.xlsx**](./hebrew_false_friends_dataset/hebrew_false_friends.xlsx) — Final dataset in Excel format.

**Note:** The CSV files are encoded in UTF-8. If Hebrew characters do not display correctly in the browser preview, please download the files.


## Dictionary resources used

Biblical Hebrew lexical data were extracted from:

- **Open Scriptures Hebrew Lexicon (Brown–Driver–Briggs Hebrew and English Lexicon)**  
  https://github.com/openscriptures/HebrewLexicon

Lemma forms were obtained from the accompanying **LexicalIndex.xml** index.

Modern Hebrew lexical items were obtained from:

- **Kaikki.org Hebrew dictionary dataset**  
  https://kaikki.org/dictionary/Hebrew/

Derived from Wiktionary using:

- **Wiktextract**  
  https://github.com/tatuylonen/wiktextract




## Citation

If you use this code in your research, please cite the corresponding article.


