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
- [**hebrew_false_friends.py**](./hebrew_false_friends_dataset/hebrew_false_friends.py) — Code for derivation of candidate word pairs. 


## Greek Human Annotation Dataset

- [**greek_human_annotations.csv**](./greek_human_annotations.csv) - This dataset comprises 100 Ancient and Modern Greek word pairs selected for the human evaluation of the proposed semantic change measurement method. The dataset includes the individual anonymised annotations, a conservative provisional human reference (retaining the lower rating in cases of disagreement), and the mean of the available human ratings for valid pairs. It also contains the automatically calculated semantic distances and corresponding bands.


## Additional Information 
- [**detailed_results_table.pdf**](./detailed_results_table.pdf) — Detailed table of experimentation results resulting from different preprocessing settings.
- [**methodological_choices.pdf**](./methodological_choices.pdf) — Language-specific methodological choices for the calculation of cosine distance between dictionary definitions.



## Citation

If you use this code in your research, please cite the corresponding article.


