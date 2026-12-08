# Acknowledgments and Citations

This project uses data and ideas from the sources below. 

## GPT-HateCheck (functional-test design)

Jin, Y., Wanner, L., & Shvets, A. (2024). GPT-HateCheck: Can LLMs write better functional tests for hate speech detection? In *Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024)* (pp. 7867–7885). ELRA and ICCL. https://aclanthology.org/2024.lrec-main.694/

```bibtex
@inproceedings{jin-etal-2024-gpt,
    title = "{GPT}-{H}ate{C}heck: Can {LLM}s Write Better Functional Tests for Hate Speech Detection?",
    author = "Jin, Yiping  and
      Wanner, Leo  and
      Shvets, Alexander",
    booktitle = "Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024)",
    month = may,
    year = "2024",
    address = "Torino, Italia",
    publisher = "ELRA and ICCL",
    url = "[https://aclanthology.org/2024.lrec-main.694](https://aclanthology.org/2024.lrec-main.694)",
    pages = "7867--7885"
}
```

## Gab hate speech data

Gab data comes from the benchmark dataset of Qian et al. (2019), available at
https://github.com/jing-qian/A-Benchmark-Dataset-for-Learning-to-Intervene-in-Online-Hate-Speech

Qian, J., Bethke, A., Liu, Y., Belding, E., & Wang, W. Y. (2019). A benchmark dataset for learning to intervene in online hate speech. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)* (pp. 4755–4764). Association for Computational Linguistics. https://doi.org/10.18653/v1/D19-1482

The dataset is licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/), so use is non-commercial and requires attribution. This repo does not redistribute the raw data.

## ISAAC (Reddit data)

Reddit data comes from the Illinois Social Attitudes Aggregate Corpus (ISAAC), accessed at
https://huggingface.co/datasets/BabakScrapes/isaac-reddit

Hemmatian, B., Hadjarab, S., Chen, J., & Kurdi, B. (2026). *The Illinois Social Attitudes Aggregate Corpus (ISAAC): An open tool and reproducible pipeline for analyzing social group discourse at scale* (arXiv:2609.27059). arXiv. https://arxiv.org/abs/2609.27059

The hate speech labels used here were added by the authors of this project and are not part of ISAAC. Follow ISAAC's own terms of use, including its restrictions on re-identifying users.