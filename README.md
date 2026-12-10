# NLPBeasts at AraSeg 2026: Paragraph-Aware Arabic Sentence Segmentation

Code for our system paper at the AraSeg 2026 shared task, Paragraph-Aware (PA) Closed track:

> Michael Reda Salieb, Andrew Aziz, Kyrollos Zakaria Soliman and Mina Nady Serbana Shaker. 2026.
> **NLPBeasts at AraSeg Shared Task 2026: A Character-Word BiLSTM-CRF for Paragraph-Aware Arabic Sentence Segmentation.**
> In *Proceedings of The Fourth Arabic Natural Language Processing Conference (ArabicNLP 2026): Shared Tasks*, pages 933–937, Budapest, Hungary. Association for Computational Linguistics.
> [Paper](https://aclanthology.org/2026.arabicnlp-sharedtasks.115/) · [DOI: 10.18653/2026.arabicnlp-sharedtasks.115](https://doi.org/10.18653/2026.arabicnlp-sharedtasks.115)

## Task

Sentence segmentation is framed as binary classification per token: each token is labelled `1` if a sentence ends at that token and `0` otherwise. The PA track keeps paragraph breaks (newline tokens) in the input. In the closed track, systems may not use any external data, pretrained embeddings or pretrained language models.

## Systems

| Script | Model | Notes |
|---|---|---|
| `crf_baseline.py` | Linear-chain CRF (`sklearn-crfsuite`) | Handcrafted features: token identity and shape in a ±2 window, strong and weak Arabic punctuation, brackets, and distance to the previous and next paragraph break. Trains in about a minute on a CPU. |
| `bilstm_crf.py` | Character + word BiLSTM with a CRF decoder (PyTorch, `pytorch-crf`) | Word embeddings concatenated with a character-level BiLSTM, fed into a 2-layer BiLSTM and then a CRF. Trained from scratch. Long documents are split into chunks of at most `--max_len` tokens, and the predictions are joined back into whole documents before scoring. |

Both scripts:

- score with macro-averaged precision, recall and F1 over documents on the boundary class, matching the shared task's scorer;
- test on dev whether forcing the last token of each document to be a boundary helps, and apply it to the blind test only if it does;
- write a submission file called `prediction` and zip it as `prediction.zip`.

## Results

On the blind test set, the BiLSTM-CRF scored **P = 86.37, R = 90.51, F1 = 87.60**. The feature-based CRF levels off at about 82–83% recall whatever the regularisation strength. The BiLSTM-CRF recovers many of the boundaries the CRF misses. See the paper for the ablations on chunk length and CPU vs. GPU training.

## Setup

```bash
pip install -r requirements.txt
```

A CUDA GPU is used automatically if one is available. Training also runs on a CPU, only more slowly.

## Data

The scripts download the data from the Hugging Face Hub:

- `MBZUAI/AraSeg-2026-Shared-Task-PA` (train and dev)
- `MBZUAI/AraSeg-2026-Shared-Task-PA-Blind` (blind test, which needs an access token from the organisers)

No data is included in this repository. Request access from the shared-task organisers, and pass your own tokens on the command line. Never write a token into the code.

## Usage

Feature-based CRF baseline:

```bash
python crf_baseline.py --blind_token <YOUR_BLIND_TEST_HF_TOKEN> --use_dev_in_train
```

BiLSTM-CRF, with the settings of our submission:

```bash
python bilstm_crf.py --blind_token <YOUR_BLIND_TEST_HF_TOKEN> \
                     --epochs 40 --use_dev_in_train --max_len 300 --batch_size 4
```

Options of `bilstm_crf.py`:

| Option | Default | Meaning |
|---|---|---|
| `--hf_token_public` | none | Token for the train/dev dataset, if it is gated |
| `--blind_token` | required | Token for the blind test dataset |
| `--epochs` | 40 | Maximum number of training epochs |
| `--patience` | 6 | Early stopping on dev F1 |
| `--batch_size` | 4 | Chunks per batch |
| `--max_len` | 300 | Maximum tokens per chunk; lower it if you run out of memory |
| `--lr` | 1e-3 | Adam learning rate |
| `--use_dev_in_train` | off | After model selection, fine-tune briefly on dev before predicting |
| `--out_dir` | `.` | Where to write `prediction` and `prediction.zip` |

The random seed is fixed at 13.

## Citation

```bibtex
@inproceedings{salieb-etal-2026-nlpbeasts,
    title = "{NLPB}easts at {A}ra{S}eg Shared Task 2026: A Character-Word {B}i{LSTM}-{CRF} for Paragraph-Aware {A}rabic Sentence Segmentation",
    author = "Salieb, Michael Reda  and
      Aziz, Andrew  and
      Soliman, Kyrollos Zakaria  and
      Shaker, Mina Nady Serbana",
    booktitle = "Proceedings of The Fourth {A}rabic Natural Language Processing Conference: Shared Tasks",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.arabicnlp-sharedtasks.115/",
    doi = "10.18653/2026.arabicnlp-sharedtasks.115",
    pages = "933--937"
}
```

## License

MIT. See [LICENSE](LICENSE).
