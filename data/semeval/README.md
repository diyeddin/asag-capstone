---
dataset_info:
  features:
  - name: question_id
    dtype: string
  - name: question
    dtype: string
  - name: question_qtype
    dtype: string
  - name: question_module
    dtype: string
  - name: question_stype
    dtype: string
  - name: reference_answer
    dtype: string
  - name: reference_answer_quality
    dtype: string
  - name: student_answer
    dtype: string
  - name: label_5way
    dtype: string
  - name: test_set
    dtype: string
  splits:
  - name: train
    num_bytes: 3367208
    num_examples: 10670
  - name: test
    num_bytes: 495965
    num_examples: 1489
  download_size: 202526
  dataset_size: 3863173
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: test
    path: data/test-*
license: cc
task_categories:
- text-classification
- text-generation
language:
- en
tags:
- automated-short-answer-gading
- natural-language-understanding
- natural-language-inference
- recognizing-textual-entailment
- education
pretty_name: SemEval 2013 task 7 - Beetle - 5-way
size_categories:
- 10K<n<100K
---
# Dataset Card

This dataset is [Atomi](https://huggingface.co/Atomi)'s version of the _BEETLE_ subset of the [SemEval 2013 Task 7 dataset](https://aclanthology.org/S13-2045.pdf), containing ~12,000 examples of question, reference answer and student answer triples graded by domain experts. The current version contains 56 unique questions in an electricity and circuits domain, up to 8 reference answers (of various quality) per question, approximately 4,795 unique student answers of 1-2 sentences, and grading labels following a 5-way classification.


## Uses

### Direct Use

This dataset was created for evaluating and benchmarking machine learning models for Automated Short Answer Grading (ASAG). The **SemEval 2013 Task 7** dataset is one of the most common datasets used in ASAG research.

### Out-of-Scope Use

This dataset is intended for research purposes only. It covers a very niche education domain and should not be used to build ASAG systems for real-world/commercial use cases. This will likely lead to poor generalisation as well as potentially helpless and harmful feedback to students.


## Dataset Sources

Our version of the dataset comes from this [Kaggle dataset](https://www.kaggle.com/datasets/smiles28/semeval-2013-2-and-3-way). The XML files have been preprocessed to combine all partitions into a single dataset.

The Kaggle dataset only contains the 2-way or 3-way labels. [An additional Github repository](https://github.com/ashudeep/Student-Response-Analysis) was used to source the original 5-way labels for the _BEETLE_ subset.

Finally some preprocessing was done to filter out some records and columns and generate a simplified version of the dataset.


### Annotation process

See the original [SemEval 2013 Task 7 publication](https://aclanthology.org/S13-2045.pdf).


## Dataset Structure

### Grading Ontology
| 5-way classification label |
| --- |
| correct |
| partly_correct_incomplete |
| contradictory |
| irrelevant |
| non_domain |

### Data Instances

Please use the **Dataset Viewer** to inspect data instances.

### Data Fields

- `question`: `string`, the question text
- `question_id`: `string`, the question ID
- `question_qtype`,: `string`, the type of question
- `question_module`: `string`, the question module
- `question_stype`: `string`, the question sub-type
- `reference_answer`: `string`, the reference answer text
- `reference_answer_quality`: `string`, the quality type of the reference answer
- `student_answer`: `string`, the student answer text
- `label_5way`: `string`, the 5-way classification label

### Data Splits

The dataset is split into a training and test set as follows:
* `train`: 10,670 rows
* `test`: 1,489 rows, with the following sub-sets:
  * `unseen-answers`: 560 rows
  * `unseen-questions`: 929 rows


## Personal and Sensitive Information

No personal and sensistive information is included in the dataset.


## References

- [(2013b) SemEval-2013 Task 7: The Joint Student Response Analysis and 8th
Recognizing Textual Entailment Challenge](https://aclanthology.org/S13-2045.pdf)

## Dataset Card Contacts
- [Thierry Wendling](https://huggingface.co/thierrywendling)
- [Ian Astalosh](https://huggingface.co/ian-astalosh)